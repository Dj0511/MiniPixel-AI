"""DDPM training objective, single-step execution, and checkpoint utilities."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from minipixel.diffusion import ForwardDiffusion


@dataclass(frozen=True)
class StepMetrics:
    """Metrics recorded from a single optimization step."""

    iteration: int
    loss: float
    grad_norm: float
    lr: float
    iter_time_ms: float
    gpu_mem_allocated_mb: Optional[float]
    gpu_mem_peak_mb: Optional[float]


def compute_ddpm_loss(
    model: nn.Module,
    forward_diffusion: ForwardDiffusion,
    x_0: torch.Tensor,
    t: Optional[torch.Tensor] = None,
    noise: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the standard DDPM noise-prediction MSE objective:

        L = E[||epsilon - epsilon_theta(x_t, t)||^2]

    Uses ForwardDiffusion.q_sample() without duplicating diffusion equations.
    """
    batch_size = x_0.shape[0]
    if t is None:
        t = torch.randint(
            0,
            forward_diffusion.schedule.timesteps,
            (batch_size,),
            device=x_0.device,
            dtype=torch.long,
        )
    else:
        t = t.to(device=x_0.device, dtype=torch.long)

    if noise is None:
        noise = torch.randn_like(x_0)
    else:
        noise = noise.to(device=x_0.device, dtype=x_0.dtype)

    x_t, target_noise = forward_diffusion.q_sample(x_0, t, noise=noise)
    pred_noise = model(x_t, t)
    loss = F.mse_loss(pred_noise, target_noise)
    return loss, pred_noise, target_noise


def _sync_if_cuda(device: torch.device) -> None:
    """Synchronize CUDA stream for accurate wall-clock timing."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def ddpm_train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    forward_diffusion: ForwardDiffusion,
    x_0: torch.Tensor,
    iteration: int,
    t: Optional[torch.Tensor] = None,
    noise: Optional[torch.Tensor] = None,
    grad_clip_norm: Optional[float] = 1.0,
) -> StepMetrics:
    """Run one fp32 DDPM training step: forward, MSE loss, backward, and AdamW update."""
    model.train()
    device = x_0.device

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync_if_cuda(device)
    start_t = time.perf_counter()

    optimizer.zero_grad(set_to_none=True)
    loss, _, _ = compute_ddpm_loss(
        model=model,
        forward_diffusion=forward_diffusion,
        x_0=x_0,
        t=t,
        noise=noise,
    )

    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite loss encountered at iteration {iteration}: {loss.item()}")

    loss.backward()

    if grad_clip_norm is not None and grad_clip_norm > 0.0:
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        grad_norm = float(grad_norm_tensor.item())
    else:
        total_sq = sum(
            float(p.grad.detach().pow(2).sum().item())
            for p in model.parameters()
            if p.grad is not None
        )
        grad_norm = total_sq**0.5

    optimizer.step()
    _sync_if_cuda(device)
    iter_time_ms = (time.perf_counter() - start_t) * 1000.0

    current_lr = float(optimizer.param_groups[0]["lr"])
    mem_alloc_mb: Optional[float] = None
    mem_peak_mb: Optional[float] = None
    if device.type == "cuda":
        mem_alloc_mb = torch.cuda.memory_allocated(device) / (1024**2)
        mem_peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

    return StepMetrics(
        iteration=iteration,
        loss=float(loss.item()),
        grad_norm=grad_norm,
        lr=current_lr,
        iter_time_ms=iter_time_ms,
        gpu_mem_allocated_mb=mem_alloc_mb,
        gpu_mem_peak_mb=mem_peak_mb,
    )


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> Path:
    """Save model weights, optional optimizer state, and metadata safely."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
    return path


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Load model weights (and optional optimizer state) from a checkpoint file."""
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return dict(payload.get("metadata", {}))


class ExponentialMovingAverage:
    """Maintains an exponential moving average (EMA) shadow copy of model weights.

    EMA smooths noisy SGD/AdamW parameter updates:
        theta_ema <- decay * theta_ema + (1 - decay) * theta
    Using EMA weights for validation and sampling typically produces sharper,
    more consistent generated images.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        self.decay = decay
        self.ema_model = copy.deepcopy(model).eval()
        for param in self.ema_model.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update EMA parameters and buffers from the live training model."""
        one_minus_decay = 1.0 - self.decay
        for ema_param, param in zip(self.ema_model.parameters(), model.parameters()):
            ema_param.mul_(self.decay).add_(param.detach(), alpha=one_minus_decay)
        for ema_buf, buf in zip(self.ema_model.buffers(), model.buffers()):
            ema_buf.copy_(buf)

    def state_dict(self) -> dict[str, Any]:
        """Serialize EMA decay and shadow model weights."""
        return {
            "decay": self.decay,
            "model_state_dict": self.ema_model.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore EMA decay and shadow model weights."""
        self.decay = float(state["decay"])
        self.ema_model.load_state_dict(state["model_state_dict"])
        self.ema_model.eval()
        for param in self.ema_model.parameters():
            param.requires_grad_(False)


@dataclass(frozen=True)
class EpochMetrics:
    """Per-epoch training and validation metrics."""

    epoch: int
    global_step: int
    train_loss: float
    val_loss: float
    lr: float
    epoch_duration_sec: float
    gpu_mem_allocated_mb: Optional[float]
    peak_vram_mb: Optional[float]
    throughput_img_per_sec: float


@dataclass(frozen=True)
class BenchmarkResult:
    """Hardware benchmark result for a candidate batch size and precision mode."""

    batch_size: int
    use_amp: bool
    avg_step_ms: float
    throughput_img_per_sec: float
    peak_vram_mb: Optional[float]
    est_epoch_sec: float
    est_50_epochs_min: float
    stable: bool
    max_loss_diff_vs_fp32: Optional[float] = None


def capture_rng_states() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states for exact resume."""
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: dict[str, Any]) -> None:
    """Restore RNG states saved inside a training checkpoint."""
    if not states:
        return
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        cpu_state = states["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            cpu_state = cpu_state.detach().to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(cpu_state)
    if "torch_cuda" in states and torch.cuda.is_available():
        cuda_states = [
            s.detach().to(device="cpu", dtype=torch.uint8) if isinstance(s, torch.Tensor) else s
            for s in states["torch_cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def train_one_epoch(
    model: nn.Module,
    ema: ExponentialMovingAverage,
    optimizer: torch.optim.Optimizer,
    forward_diffusion: ForwardDiffusion,
    train_loader: DataLoader,
    device: torch.device,
    epoch: int,
    global_step: int,
    grad_clip_norm: float = 1.0,
    use_amp: bool = False,
    scaler: Optional[torch.amp.GradScaler] = None,
    log_interval: int = 200,
) -> tuple[float, int, Optional[float], Optional[float], float]:
    """Train for one full pass over train_loader and update EMA weights every step."""
    model.train()
    amp_active = bool(use_amp and device.type == "cuda")
    if amp_active and scaler is None:
        scaler = torch.amp.GradScaler("cuda")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync_if_cuda(device)
    start_t = time.perf_counter()

    total_loss = 0.0
    total_images = 0
    num_batches = len(train_loader)

    for batch_idx, (images, _) in enumerate(train_loader, start=1):
        x_0 = images.to(device, non_blocking=(device.type == "cuda"))
        batch_n = x_0.shape[0]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_active):
            loss, _, _ = compute_ddpm_loss(model=model, forward_diffusion=forward_diffusion, x_0=x_0)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite training loss at epoch {epoch}, step {global_step + 1}: {loss.item()}"
            )

        if amp_active and scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip_norm > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        ema.update(model)
        global_step += 1

        total_loss += float(loss.item()) * batch_n
        total_images += batch_n

        if log_interval > 0 and (batch_idx % log_interval == 0 or batch_idx == num_batches):
            running_avg = total_loss / max(total_images, 1)
            print(
                f"  [Epoch {epoch}] step {batch_idx:4d}/{num_batches} "
                f"(global={global_step}) | running_train_loss={running_avg:.6f}"
            )

    _sync_if_cuda(device)
    elapsed = max(time.perf_counter() - start_t, 1e-6)
    mean_loss = total_loss / max(total_images, 1)
    throughput = total_images / elapsed

    mem_alloc_mb: Optional[float] = None
    peak_vram_mb: Optional[float] = None
    if device.type == "cuda":
        mem_alloc_mb = torch.cuda.memory_allocated(device) / (1024**2)
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

    return mean_loss, global_step, mem_alloc_mb, peak_vram_mb, throughput


@torch.no_grad()
def evaluate_validation(
    ema_model: nn.Module,
    forward_diffusion: ForwardDiffusion,
    val_loader: DataLoader,
    device: torch.device,
    seed: int = 42,
    use_amp: bool = False,
) -> float:
    """Evaluate mean DDPM noise-prediction loss on val_loader using EMA weights.

    Uses a deterministic local generator so validation batches receive identical
    timesteps and noise across every epoch for clean epoch-to-epoch comparison.
    """
    ema_model.eval()
    amp_active = bool(use_amp and device.type == "cuda")
    val_gen = torch.Generator(device="cpu").manual_seed(seed)

    total_loss = 0.0
    total_images = 0
    timesteps = forward_diffusion.schedule.timesteps

    for images, _ in val_loader:
        x_0 = images.to(device, non_blocking=(device.type == "cuda"))
        batch_n = x_0.shape[0]

        t = torch.randint(0, timesteps, (batch_n,), generator=val_gen, dtype=torch.long).to(device)
        noise = torch.randn(x_0.shape, generator=val_gen, dtype=x_0.dtype).to(device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_active):
            loss, _, _ = compute_ddpm_loss(
                model=ema_model,
                forward_diffusion=forward_diffusion,
                x_0=x_0,
                t=t,
                noise=noise,
            )

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite validation loss: {loss.item()}")

        total_loss += float(loss.item()) * batch_n
        total_images += batch_n

    return total_loss / max(total_images, 1)


def save_training_checkpoint(
    path: Path,
    model: nn.Module,
    ema: ExponentialMovingAverage,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    config_dict: dict[str, Any],
    history: list[dict[str, Any]],
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Path:
    """Atomically save a full recoverable training checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "config": config_dict,
        "history": history,
        "rng_states": capture_rng_states(),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
    return path


def load_training_checkpoint(
    path: Path,
    model: nn.Module,
    ema: ExponentialMovingAverage,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    map_location: torch.device | str = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Restore model, EMA, optimizer, scheduler, scaler, RNG states, and metadata."""
    if not path.exists():
        raise FileNotFoundError(f"Training checkpoint not found: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if "ema_state_dict" in payload:
        ema.load_state_dict(payload["ema_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None and payload.get("scaler_state_dict") is not None:
        scaler.load_state_dict(payload["scaler_state_dict"])
    if restore_rng and "rng_states" in payload:
        restore_rng_states(payload["rng_states"])
    return {
        "epoch": int(payload.get("epoch", 0)),
        "global_step": int(payload.get("global_step", 0)),
        "best_val_loss": float(payload.get("best_val_loss", float("inf"))),
        "history": list(payload.get("history", [])),
        "config": payload.get("config", {}),
    }


def benchmark_batch_sizes(
    model_factory: Any,
    forward_diffusion: ForwardDiffusion,
    device: torch.device,
    batch_sizes: tuple[int, ...] = (16, 32),
    train_dataset_size: int = 45000,
    val_dataset_size: int = 5000,
    warmup_steps: int = 3,
    measure_steps: int = 10,
    test_amp: bool = True,
) -> list[BenchmarkResult]:
    """Benchmark batch sizes (fp32 and optional AMP stability) before full training."""
    results: list[BenchmarkResult] = []
    modes: list[bool] = [False, True] if (test_amp and device.type == "cuda") else [False]

    for batch_size in batch_sizes:
        # Fixed reference batch to compare fp32 vs AMP numerical consistency
        torch.manual_seed(42)
        ref_x = torch.randn(batch_size, 3, 16, 16, device=device)
        ref_t = torch.randint(0, forward_diffusion.schedule.timesteps, (batch_size,), device=device)
        ref_noise = torch.randn_like(ref_x)
        fp32_ref_loss: Optional[float] = None

        for use_amp in modes:
            torch.manual_seed(123)
            model = model_factory().to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
            scaler = torch.amp.GradScaler("cuda") if use_amp else None

            # Numerical consistency check against fp32 on identical inputs
            model.eval()
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    check_loss, _, _ = compute_ddpm_loss(
                        model, forward_diffusion, ref_x, t=ref_t, noise=ref_noise
                    )
            check_val = float(check_loss.item())
            loss_diff = None
            if not use_amp:
                fp32_ref_loss = check_val
            elif fp32_ref_loss is not None:
                loss_diff = abs(check_val - fp32_ref_loss)

            model.train()
            stable = bool(torch.isfinite(check_loss)) and (loss_diff is None or loss_diff < 1e-2)

            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            timings_ms: list[float] = []
            try:
                for step_idx in range(warmup_steps + measure_steps):
                    x_0 = torch.randn(batch_size, 3, 16, 16, device=device)
                    _sync_if_cuda(device)
                    t0 = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.float16, enabled=use_amp
                    ):
                        loss, _, _ = compute_ddpm_loss(model, forward_diffusion, x_0)
                    if not torch.isfinite(loss):
                        stable = False
                        break
                    if use_amp and scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    _sync_if_cuda(device)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if step_idx >= warmup_steps:
                        timings_ms.append(elapsed_ms)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    stable = False
                else:
                    raise

            peak_mb = (
                torch.cuda.max_memory_allocated(device) / (1024**2)
                if device.type == "cuda"
                else None
            )
            avg_ms = sum(timings_ms) / len(timings_ms) if timings_ms else float("inf")
            img_per_sec = (batch_size / (avg_ms / 1000.0)) if avg_ms > 0 and timings_ms else 0.0
            # Include ~5% overhead for validation pass at the end of each epoch
            train_steps_per_epoch = (train_dataset_size + batch_size - 1) // batch_size
            val_steps_per_epoch = (val_dataset_size + batch_size - 1) // batch_size
            est_epoch_sec = (train_steps_per_epoch * avg_ms + val_steps_per_epoch * avg_ms * 0.35) / 1000.0
            est_50_min = (est_epoch_sec * 50.0) / 60.0

            results.append(
                BenchmarkResult(
                    batch_size=batch_size,
                    use_amp=use_amp,
                    avg_step_ms=avg_ms,
                    throughput_img_per_sec=img_per_sec,
                    peak_vram_mb=peak_mb,
                    est_epoch_sec=est_epoch_sec,
                    est_50_epochs_min=est_50_min,
                    stable=stable,
                    max_loss_diff_vs_fp32=loss_diff,
                )
            )
            del model, optimizer, scaler
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return results
