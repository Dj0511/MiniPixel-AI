"""Inference and PNG export utilities for MiniPixel AI (Milestone 9)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

from minipixel.config import ProjectConfig
from minipixel.data import save_tensor_grid, tensor_to_pil
from minipixel.diffusion import ReverseDiffusion
from minipixel.model import MiniUNet, count_parameters
from minipixel.training import ExponentialMovingAverage, load_training_checkpoint


@dataclass(frozen=True)
class GenerationSummary:
    """Metadata and performance metrics from an image generation run."""

    checkpoint_path: str
    checkpoint_epoch: Optional[int]
    used_ema: bool
    num_images: int
    image_size: int
    channels: int
    sampling_steps: int
    device: str
    inference_time_sec: float
    peak_vram_mb: Optional[float]
    total_params: int
    grid_path: str
    individual_paths: tuple[str, ...]


def load_model_for_inference(
    cfg: ProjectConfig,
    checkpoint_path: Path,
    device: torch.device,
    use_ema: bool = True,
) -> tuple[torch.nn.Module, dict[str, Any], bool]:
    """Load MiniUNet weights from a checkpoint, preferring EMA weights when present."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Trained checkpoint not found: {checkpoint_path}")

    raw_payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    has_ema = "ema_state_dict" in raw_payload

    model = MiniUNet.from_config(cfg.model).to(device)
    if has_ema and use_ema:
        ema = ExponentialMovingAverage(model, decay=cfg.training.ema_decay)
        meta = load_training_checkpoint(
            checkpoint_path,
            model=model,
            ema=ema,
            map_location=device,
            restore_rng=False,
        )
        eval_model = ema.ema_model.eval()
        used_ema = True
    else:
        model.load_state_dict(raw_payload["model_state_dict"])
        eval_model = model.eval()
        meta = {
            "epoch": raw_payload.get("epoch", raw_payload.get("metadata", {}).get("epoch")),
            "best_val_loss": raw_payload.get("best_val_loss"),
        }
        used_ema = False

    return eval_model, meta, used_ema


@torch.no_grad()
def generate_images(
    model: torch.nn.Module,
    cfg: ProjectConfig,
    device: torch.device,
    num_images: int = 64,
    batch_size: int = 64,
    num_steps: Optional[int] = None,
    seed: int = 42,
    clip_denoised: bool = True,
) -> torch.Tensor:
    """Sample num_images x [3, 16, 16] tensors in [-1, 1] from pure Gaussian noise."""
    if num_images <= 0:
        raise ValueError(f"num_images must be positive, got {num_images}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    sampler = ReverseDiffusion.from_config(cfg.diffusion).to(device)
    batches: list[torch.Tensor] = []
    remaining = num_images
    batch_idx = 0

    while remaining > 0:
        curr_n = min(batch_size, remaining)
        batch_seed = seed + batch_idx
        imgs, _ = sampler.sample(
            model=model,
            shape=(curr_n, cfg.data.channels, cfg.data.image_size, cfg.data.image_size),
            device=device,
            num_steps=num_steps,
            clip_denoised=clip_denoised,
            seed=batch_seed,
        )
        batches.append(imgs.cpu())
        remaining -= curr_n
        batch_idx += 1

    return torch.cat(batches, dim=0)


def save_generated_outputs(
    images: torch.Tensor,
    output_dir: Path,
    nrow: int = 8,
    padding: int = 2,
) -> tuple[Path, list[Path]]:
    """Save individual 16x16 RGB PNGs and a native-resolution PNG grid."""
    output_dir.mkdir(parents=True, exist_ok=True)
    individual_paths: list[Path] = []

    for idx in range(images.shape[0]):
        pil_img = tensor_to_pil(images[idx])
        file_path = output_dir / f"sample_{idx + 1:04d}.png"
        pil_img.save(file_path, format="PNG")
        individual_paths.append(file_path)

    grid_path = save_tensor_grid(
        images,
        output_dir / "generated_grid.png",
        nrow=nrow,
        padding=padding,
    )
    return grid_path, individual_paths


def generate_from_checkpoint(
    cfg: ProjectConfig,
    checkpoint_path: Path,
    output_dir: Path,
    device: torch.device,
    num_images: int = 64,
    batch_size: int = 64,
    nrow: int = 8,
    num_steps: Optional[int] = None,
    seed: int = 42,
    use_ema: bool = True,
) -> GenerationSummary:
    """End-to-end generation: load checkpoint -> sample -> export PNGs and grid."""
    eval_model, meta, used_ema = load_model_for_inference(
        cfg=cfg,
        checkpoint_path=checkpoint_path,
        device=device,
        use_ema=use_ema,
    )
    total_params, _ = count_parameters(eval_model)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    images = generate_images(
        model=eval_model,
        cfg=cfg,
        device=device,
        num_images=num_images,
        batch_size=batch_size,
        num_steps=num_steps,
        seed=seed,
        clip_denoised=True,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_sec = time.perf_counter() - t0

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else None
    )

    grid_path, individual_paths = save_generated_outputs(
        images=images,
        output_dir=output_dir,
        nrow=nrow,
        padding=2,
    )

    return GenerationSummary(
        checkpoint_path=str(checkpoint_path),
        checkpoint_epoch=meta.get("epoch"),
        used_ema=used_ema,
        num_images=num_images,
        image_size=cfg.data.image_size,
        channels=cfg.data.channels,
        sampling_steps=num_steps or cfg.diffusion.timesteps,
        device=str(device),
        inference_time_sec=round(elapsed_sec, 3),
        peak_vram_mb=round(peak_vram_mb, 2) if peak_vram_mb is not None else None,
        total_params=total_params,
        grid_path=str(grid_path),
        individual_paths=tuple(str(p) for p in individual_paths),
    )
