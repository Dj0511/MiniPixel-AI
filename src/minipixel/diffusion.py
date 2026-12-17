"""DDPM noise schedule and forward diffusion process (Milestone 4).

Implements the mathematical forward noising process q(x_t | x_0) in PyTorch
without high-level diffusion wrappers. Reverse diffusion and sampling will be
added in Milestone 8.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from minipixel.config import DiffusionConfig


def build_beta_schedule(
    timesteps: int = 1000,
    beta_schedule: str = "linear",
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> torch.Tensor:
    """Create a 1D tensor of per-step noise variances beta_t in (0, 1)."""
    if timesteps <= 1:
        raise ValueError(f"timesteps must be > 1, got {timesteps}")
    if not (0.0 < beta_start < beta_end < 1.0):
        raise ValueError(
            f"Require 0 < beta_start < beta_end < 1, got start={beta_start}, end={beta_end}"
        )

    if beta_schedule == "linear":
        return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)
    raise ValueError(
        f"Unsupported beta_schedule '{beta_schedule}'. Supported schedules: 'linear'."
    )


def extract_by_timestep(
    schedule: torch.Tensor,
    t: torch.Tensor,
    target_shape: tuple[int, ...],
) -> torch.Tensor:
    """Gather values from a 1D schedule at indices t and reshape for broadcasting.

    Args:
        schedule: 1D tensor of shape [T].
        t: 1D integer tensor of timesteps of shape [B].
        target_shape: Shape of the image tensor [B, C, H, W].

    Returns:
        Tensor of shape [B, 1, 1, 1] (matching len(target_shape)) on schedule.device.
    """
    if t.ndim != 1:
        raise ValueError(f"Timesteps tensor t must be 1D [B], got shape {tuple(t.shape)}")
    if t.shape[0] != target_shape[0]:
        raise ValueError(
            f"Batch size mismatch: t has {t.shape[0]} items, x has {target_shape[0]}"
        )
    if torch.any(t < 0) or torch.any(t >= schedule.shape[0]):
        raise ValueError(
            f"Timesteps must be in [0, {schedule.shape[0] - 1}], "
            f"got min={int(t.min())}, max={int(t.max())}"
        )

    gathered = schedule.to(device=t.device).gather(0, t.long())
    return gathered.reshape(target_shape[0], *((1,) * (len(target_shape) - 1)))


@dataclass
class NoiseSchedule:
    """Precomputed DDPM noise schedule tensors."""

    timesteps: int
    betas: torch.Tensor
    alphas: torch.Tensor
    alphas_cumprod: torch.Tensor
    sqrt_alphas_cumprod: torch.Tensor
    sqrt_one_minus_alphas_cumprod: torch.Tensor

    @classmethod
    def from_config(cls, cfg: DiffusionConfig) -> "NoiseSchedule":
        """Construct a NoiseSchedule from DiffusionConfig using float64 intermediates."""
        betas_f64 = build_beta_schedule(
            timesteps=cfg.timesteps,
            beta_schedule=cfg.beta_schedule,
            beta_start=cfg.beta_start,
            beta_end=cfg.beta_end,
        )
        alphas_f64 = 1.0 - betas_f64
        alphas_cumprod_f64 = torch.cumprod(alphas_f64, dim=0)

        return cls(
            timesteps=cfg.timesteps,
            betas=betas_f64.to(torch.float32),
            alphas=alphas_f64.to(torch.float32),
            alphas_cumprod=alphas_cumprod_f64.to(torch.float32),
            sqrt_alphas_cumprod=torch.sqrt(alphas_cumprod_f64).to(torch.float32),
            sqrt_one_minus_alphas_cumprod=torch.sqrt(1.0 - alphas_cumprod_f64).to(
                torch.float32
            ),
        )

    def to(self, device: torch.device | str) -> "NoiseSchedule":
        """Move all schedule tensors to the specified CPU or CUDA device."""
        return NoiseSchedule(
            timesteps=self.timesteps,
            betas=self.betas.to(device),
            alphas=self.alphas.to(device),
            alphas_cumprod=self.alphas_cumprod.to(device),
            sqrt_alphas_cumprod=self.sqrt_alphas_cumprod.to(device),
            sqrt_one_minus_alphas_cumprod=self.sqrt_one_minus_alphas_cumprod.to(device),
        )


class ForwardDiffusion:
    """Closed-form DDPM forward noising process q(x_t | x_0)."""

    def __init__(self, schedule: NoiseSchedule) -> None:
        self.schedule = schedule

    @classmethod
    def from_config(cls, cfg: DiffusionConfig) -> "ForwardDiffusion":
        """Create a ForwardDiffusion instance from DiffusionConfig."""
        return cls(NoiseSchedule.from_config(cfg))

    def to(self, device: torch.device | str) -> "ForwardDiffusion":
        """Return a view with schedule tensors on the target device."""
        self.schedule = self.schedule.to(device)
        return self

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample x_t directly at arbitrary timesteps t:

            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon

        Args:
            x_0: Clean image batch [B, C, H, W] normalized to [-1, 1].
            t: Integer timesteps [B] in [0, T - 1].
            noise: Optional pre-sampled Gaussian noise epsilon ~ N(0, I).

        Returns:
            Tuple (x_t, noise), both of shape [B, C, H, W].
        """
        if x_0.ndim != 4:
            raise ValueError(f"Expected 4D tensor [B, C, H, W], got {tuple(x_0.shape)}")

        if self.schedule.betas.device != x_0.device:
            self.to(x_0.device)
        if t.device != x_0.device:
            t = t.to(x_0.device)

        if noise is None:
            noise = torch.randn_like(x_0)
        elif noise.shape != x_0.shape:
            raise ValueError(
                f"noise shape {tuple(noise.shape)} must match x_0 shape {tuple(x_0.shape)}"
            )

        sqrt_alpha_bar = extract_by_timestep(
            self.schedule.sqrt_alphas_cumprod, t, x_0.shape
        )
        sqrt_one_minus_alpha_bar = extract_by_timestep(
            self.schedule.sqrt_one_minus_alphas_cumprod, t, x_0.shape
        )

        x_t = sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise
        return x_t, noise


def build_sampling_timesteps(total_timesteps: int, num_steps: Optional[int] = None) -> list[int]:
    """Build a strictly decreasing list of diffusion timesteps from T-1 down to 0."""
    steps_count = total_timesteps if num_steps is None else num_steps
    if steps_count < 1 or steps_count > total_timesteps:
        raise ValueError(
            f"num_steps must be in [1, {total_timesteps}], got {steps_count}"
        )
    if steps_count == total_timesteps:
        return list(range(total_timesteps - 1, -1, -1))
    if steps_count == 1:
        return [total_timesteps - 1]

    raw = torch.linspace(total_timesteps - 1, 0, steps=steps_count)
    timesteps = [int(round(float(v))) for v in raw]
    # Guarantee strictly decreasing integers ending at 0
    timesteps[0] = total_timesteps - 1
    timesteps[-1] = 0
    for i in range(1, len(timesteps)):
        if timesteps[i] >= timesteps[i - 1]:
            timesteps[i] = timesteps[i - 1] - 1
    if timesteps[-1] < 0:
        raise ValueError(f"Could not construct {steps_count} unique steps in [0, {total_timesteps - 1}]")
    return timesteps


class ReverseDiffusion:
    """DDPM reverse denoising sampler p_theta(x_{t-1} | x_t)."""

    def __init__(self, schedule: NoiseSchedule) -> None:
        self.schedule = schedule

    @classmethod
    def from_config(cls, cfg: DiffusionConfig) -> "ReverseDiffusion":
        """Create a ReverseDiffusion sampler from DiffusionConfig."""
        return cls(NoiseSchedule.from_config(cfg))

    def to(self, device: torch.device | str) -> "ReverseDiffusion":
        """Move schedule tensors to the specified device."""
        self.schedule = self.schedule.to(device)
        return self

    @torch.no_grad()
    def p_sample_step(
        self,
        model: torch.nn.Module,
        x_t: torch.Tensor,
        t_curr: int,
        t_prev: int,
        clip_denoised: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Execute a single reverse DDPM step from t_curr -> t_prev (-1 means final x_0)."""
        if self.schedule.betas.device != x_t.device:
            self.to(x_t.device)

        batch_size = x_t.shape[0]
        t_batch = torch.full((batch_size,), t_curr, device=x_t.device, dtype=torch.long)
        pred_noise = model(x_t, t_batch)

        alpha_bar_t = self.schedule.alphas_cumprod[t_curr]
        alpha_bar_prev = (
            self.schedule.alphas_cumprod[t_prev]
            if t_prev >= 0
            else torch.ones_like(alpha_bar_t)
        )
        alpha_step = alpha_bar_t / alpha_bar_prev
        beta_step = 1.0 - alpha_step

        # Estimate clean x_0 from x_t and predicted noise epsilon_theta(x_t, t)
        pred_x0 = (x_t - torch.sqrt(1.0 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)
        if clip_denoised:
            pred_x0 = pred_x0.clamp(-1.0, 1.0)

        # Posterior mean mu_tilde(x_t, pred_x0)
        denom = 1.0 - alpha_bar_t
        coef_x0 = (torch.sqrt(alpha_bar_prev) * beta_step) / denom
        coef_xt = (torch.sqrt(alpha_step) * (1.0 - alpha_bar_prev)) / denom
        mean = coef_x0 * pred_x0 + coef_xt * x_t

        if t_prev < 0:
            return mean

        posterior_var = (beta_step * (1.0 - alpha_bar_prev) / denom).clamp(min=1e-20)
        if generator is not None:
            noise = torch.randn(x_t.shape, device=x_t.device, dtype=x_t.dtype, generator=generator)
        else:
            noise = torch.randn_like(x_t)
        return mean + torch.sqrt(posterior_var) * noise

    @torch.no_grad()
    def sample(
        self,
        model: torch.nn.Module,
        shape: tuple[int, int, int, int],
        device: torch.device | str,
        num_steps: Optional[int] = None,
        clip_denoised: bool = True,
        seed: Optional[int] = None,
        capture_steps: Optional[set[int]] = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Generate images from pure Gaussian noise N(0, I) via reverse diffusion.

        Args:
            model: Trained noise-prediction model (EMA weights recommended).
            shape: Output batch shape (B, C, H, W), e.g. (16, 3, 16, 16).
            device: Target CPU or CUDA device.
            num_steps: Number of reverse diffusion steps (defaults to full T=1000).
            clip_denoised: Whether to clamp intermediate x_0 estimates to [-1, 1].
            seed: Optional RNG seed for reproducible noise sampling.
            capture_steps: Optional set of timesteps at which to snapshot x_t.

        Returns:
            Tuple (final_images_in_[-1,1], snapshots_dict).
        """
        target_device = torch.device(device)
        if self.schedule.betas.device != target_device:
            self.to(target_device)

        was_training = model.training
        model.eval()

        generator = (
            torch.Generator(device=target_device).manual_seed(seed)
            if seed is not None
            else None
        )
        if generator is not None:
            x = torch.randn(shape, device=target_device, dtype=torch.float32, generator=generator)
        else:
            x = torch.randn(shape, device=target_device, dtype=torch.float32)

        schedule_steps = build_sampling_timesteps(self.schedule.timesteps, num_steps=num_steps)
        snapshots: dict[int, torch.Tensor] = {}
        wanted = capture_steps or set()

        if schedule_steps[0] in wanted:
            snapshots[schedule_steps[0]] = x.detach().cpu().clone()

        for idx, t_curr in enumerate(schedule_steps):
            t_prev = schedule_steps[idx + 1] if idx + 1 < len(schedule_steps) else -1
            x = self.p_sample_step(
                model=model,
                x_t=x,
                t_curr=t_curr,
                t_prev=t_prev,
                clip_denoised=clip_denoised,
                generator=generator,
            )
            if t_prev >= 0 and t_prev in wanted:
                snapshots[t_prev] = x.detach().cpu().clone()

        final_images = x.clamp(-1.0, 1.0)
        if 0 in wanted and 0 not in snapshots:
            snapshots[0] = final_images.detach().cpu().clone()

        if was_training:
            model.train()
        return final_images, snapshots
