"""Evaluation and cross-checkpoint comparison utilities for MiniPixel AI (Milestone 10)."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
from PIL import Image, ImageDraw

from minipixel.config import ProjectConfig
from minipixel.data import save_tensor_grid, tensor_to_pil
from minipixel.generation import generate_images, load_model_for_inference
from minipixel.model import count_parameters


@dataclass(frozen=True)
class CheckpointEvalMetrics:
    """Measured model, memory, timing, and sample statistics for one checkpoint."""

    checkpoint_name: str
    checkpoint_path: str
    epoch: Optional[int]
    train_loss: Optional[float]
    val_loss: Optional[float]
    total_params: int
    checkpoint_size_mb: float
    inference_time_sec: float
    peak_vram_mb: Optional[float]
    sample_mean: float
    sample_std: float
    grid_path: str


def load_training_log(log_csv: Path) -> dict[int, dict[str, float]]:
    """Load epoch -> {train_loss, val_loss} from train_log.csv if present."""
    if not log_csv.exists():
        return {}
    metrics_by_epoch: dict[int, dict[str, float]] = {}
    with log_csv.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            epoch = int(row["epoch"])
            metrics_by_epoch[epoch] = {
                "train_loss": float(row["train_loss"]),
                "val_loss": float(row["val_loss"]),
            }
    return metrics_by_epoch


def discover_checkpoints(checkpoints_dir: Path) -> list[Path]:
    """Find sorted periodic epoch_XXXX.pt checkpoints (falling back to best.pt)."""
    if not checkpoints_dir.exists():
        return []
    epoch_ckpts = sorted(checkpoints_dir.glob("epoch_*.pt"))
    if epoch_ckpts:
        return epoch_ckpts
    best = checkpoints_dir / "best.pt"
    return [best] if best.exists() else []


def save_checkpoint_progression(
    checkpoint_samples: list[tuple[str, torch.Tensor]],
    output_path: Path,
    num_samples: int = 4,
) -> Path:
    """Render side-by-side columns comparing the same noise seeds across checkpoints."""
    if not checkpoint_samples:
        raise ValueError("checkpoint_samples must be non-empty")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = min(num_samples, checkpoint_samples[0][1].shape[0])
    cols = len(checkpoint_samples)

    cell = 96
    pad = 10
    header_h = 34
    label_h = 24
    left_margin = 76
    canvas_w = left_margin + cols * (cell + pad) + pad
    canvas_h = header_h + label_h + rows * (cell + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 8),
        "Generated Sample Evolution Across Training Checkpoints (Fixed Seeds)",
        fill=(240, 240, 245),
    )

    for col, (label, _) in enumerate(checkpoint_samples):
        x = left_margin + col * (cell + pad)
        draw.text((x, header_h), label, fill=(185, 220, 255))

    for row in range(rows):
        y = header_h + label_h + row * (cell + pad)
        draw.text((pad, y + cell // 2 - 6), f"Seed {row + 1}", fill=(215, 215, 225))
        for col, (_, imgs) in enumerate(checkpoint_samples):
            x = left_margin + col * (cell + pad)
            pil_16 = tensor_to_pil(imgs[row])
            canvas.paste(pil_16.resize((cell, cell), Image.Resampling.NEAREST), (x, y))

    canvas.save(output_path, format="PNG")
    return output_path


def evaluate_checkpoints(
    cfg: ProjectConfig,
    checkpoint_paths: list[Path],
    device: torch.device,
    num_samples: int = 16,
    nrow: int = 4,
    num_steps: Optional[int] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate checkpoints for size, params, losses, speed, VRAM, and sample grids."""
    if not checkpoint_paths:
        raise ValueError("No checkpoints provided for evaluation")

    cfg.paths.ensure_dirs()
    log_by_epoch = load_training_log(cfg.paths.logs_dir / "train_log.csv")

    results: list[CheckpointEvalMetrics] = []
    progression_inputs: list[tuple[str, torch.Tensor]] = []

    for ckpt_path in checkpoint_paths:
        eval_model, meta, _ = load_model_for_inference(
            cfg=cfg,
            checkpoint_path=ckpt_path,
            device=device,
            use_ema=True,
        )
        total_params, _ = count_parameters(eval_model)
        ckpt_size_mb = ckpt_path.stat().st_size / (1024**2)

        epoch_val = meta.get("epoch")
        epoch_int = int(epoch_val) if epoch_val is not None else None
        train_loss = None
        val_loss = meta.get("best_val_loss")
        if epoch_int is not None and epoch_int in log_by_epoch:
            train_loss = log_by_epoch[epoch_int]["train_loss"]
            val_loss = log_by_epoch[epoch_int]["val_loss"]

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        samples = generate_images(
            model=eval_model,
            cfg=cfg,
            device=device,
            num_images=num_samples,
            batch_size=num_samples,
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

        grid_name = f"eval_{ckpt_path.stem}.png"
        grid_path = save_tensor_grid(
            samples,
            cfg.paths.samples_dir / grid_name,
            nrow=nrow,
            padding=2,
        )

        label = f"Ep {epoch_int}" if epoch_int is not None else ckpt_path.stem
        progression_inputs.append((label, samples))

        results.append(
            CheckpointEvalMetrics(
                checkpoint_name=ckpt_path.name,
                checkpoint_path=str(ckpt_path),
                epoch=epoch_int,
                train_loss=round(train_loss, 6) if train_loss is not None else None,
                val_loss=round(float(val_loss), 6) if val_loss is not None else None,
                total_params=total_params,
                checkpoint_size_mb=round(ckpt_size_mb, 2),
                inference_time_sec=round(elapsed_sec, 3),
                peak_vram_mb=round(peak_vram_mb, 2) if peak_vram_mb is not None else None,
                sample_mean=round(float(samples.mean().item()), 4),
                sample_std=round(float(samples.std().item()), 4),
                grid_path=str(grid_path),
            )
        )

    progression_path = save_checkpoint_progression(
        progression_inputs,
        cfg.paths.samples_dir / "checkpoint_progression.png",
        num_samples=min(4, num_samples),
    )

    report = {
        "device": str(device),
        "sampling_steps": num_steps or cfg.diffusion.timesteps,
        "num_samples_per_checkpoint": num_samples,
        "seed": seed,
        "progression_grid": str(progression_path),
        "checkpoints": [asdict(r) for r in results],
    }
    report_path = cfg.paths.logs_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report
