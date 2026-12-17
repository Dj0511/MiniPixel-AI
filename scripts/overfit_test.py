"""Milestone 6: DDPM Training Objective and One-Batch Overfit Experiments.

Runs two distinct diagnostics on a single small batch (default 16 images):
  Experiment A: Fixed-noise memorization sanity test (fixed t and epsilon).
  Experiment B: Stochastic one-batch diffusion test (resampled t and epsilon each step).

Run from the project root:
    python scripts/overfit_test.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import PROJECT_ROOT as CFG_ROOT  # noqa: E402
from minipixel.config import ProjectConfig, recommend_config  # noqa: E402
from minipixel.data import create_dataloaders  # noqa: E402
from minipixel.diffusion import ForwardDiffusion  # noqa: E402
from minipixel.model import MiniUNet, count_parameters  # noqa: E402
from minipixel.training import (  # noqa: E402
    StepMetrics,
    compute_ddpm_loss,
    ddpm_train_step,
    save_checkpoint,
)


def set_seed(seed: int) -> None:
    """Set deterministic Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_metrics_csv(path: Path, metrics: list[StepMetrics]) -> Path:
    """Write per-iteration training metrics to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "iteration",
        "loss",
        "grad_norm",
        "lr",
        "iter_time_ms",
        "gpu_mem_allocated_mb",
        "gpu_mem_peak_mb",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics:
            writer.writerow(asdict(row))
    return path


def _draw_loss_panel(
    draw: ImageDraw.ImageDraw,
    origin_x: int,
    origin_y: int,
    width: int,
    height: int,
    losses: list[float],
    title: str,
    line_color: tuple[int, int, int],
    smooth_window: int = 15,
) -> None:
    """Draw a clean 2D loss curve panel onto a PIL canvas."""
    pad_l, pad_r, pad_t, pad_b = 58, 20, 34, 34
    plot_x0 = origin_x + pad_l
    plot_y0 = origin_y + pad_t
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    draw.rectangle(
        [origin_x, origin_y, origin_x + width, origin_y + height],
        fill=(28, 28, 34),
        outline=(65, 65, 78),
    )
    draw.text((origin_x + 14, origin_y + 10), title, fill=(235, 235, 240))
    draw.rectangle(
        [plot_x0, plot_y0, plot_x0 + plot_w, plot_y0 + plot_h],
        outline=(100, 100, 115),
    )

    if not losses:
        return

    y_min = 0.0
    y_max = max(max(losses) * 1.05, 1e-4)
    n = len(losses)

    def _to_xy(idx: int, val: float) -> tuple[float, float]:
        px = plot_x0 + (idx / max(n - 1, 1)) * plot_w
        norm_y = (val - y_min) / (y_max - y_min)
        py = plot_y0 + plot_h - norm_y * plot_h
        return px, py

    for frac in (0.0, 0.5, 1.0):
        val = y_min + frac * (y_max - y_min)
        _, py = _to_xy(0, val)
        draw.line([(plot_x0, py), (plot_x0 + plot_w, py)], fill=(48, 48, 56), width=1)
        draw.text((origin_x + 8, py - 6), f"{val:.2f}", fill=(175, 175, 185))

    raw_pts = [_to_xy(i, v) for i, v in enumerate(losses)]
    if len(raw_pts) >= 2:
        draw.line(raw_pts, fill=line_color, width=2)

    if n >= smooth_window:
        smoothed: list[tuple[float, float]] = []
        for i in range(n):
            lo = max(0, i - smooth_window + 1)
            avg = sum(losses[lo : i + 1]) / (i - lo + 1)
            smoothed.append(_to_xy(i, avg))
        draw.line(smoothed, fill=(255, 215, 110), width=2)

    draw.text((plot_x0, plot_y0 + plot_h + 8), "iter 1", fill=(175, 175, 185))
    draw.text(
        (plot_x0 + plot_w - 58, plot_y0 + plot_h + 8),
        f"iter {n}",
        fill=(175, 175, 185),
    )


def save_loss_curves_png(
    fixed_metrics: list[StepMetrics],
    stochastic_metrics: list[StepMetrics],
    output_path: Path,
) -> Path:
    """Render side-by-side loss curves for Experiment A and Experiment B."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panel_w, panel_h, gap = 540, 320, 20
    canvas = Image.new("RGB", (panel_w * 2 + gap * 3, panel_h + gap * 2), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)

    _draw_loss_panel(
        draw,
        gap,
        gap,
        panel_w,
        panel_h,
        [m.loss for m in fixed_metrics],
        "Exp A: Fixed-Noise Memorization (yellow=moving avg)",
        (100, 195, 255),
    )
    _draw_loss_panel(
        draw,
        gap * 2 + panel_w,
        gap,
        panel_w,
        panel_h,
        [m.loss for m in stochastic_metrics],
        "Exp B: Stochastic One-Batch Diffusion (yellow=moving avg)",
        (135, 230, 165),
    )
    canvas.save(output_path, format="PNG")
    return output_path


def run_fixed_noise_experiment(
    cfg: ProjectConfig,
    x_0: torch.Tensor,
    forward_diffusion: ForwardDiffusion,
    iterations: int,
    lr: float,
    checkpoint_path: Path,
) -> tuple[list[StepMetrics], dict[str, float]]:
    """Experiment A: Memorize a fixed (x_0, t, epsilon) mapping on one small batch."""
    set_seed(cfg.training.seed)
    device = x_0.device
    model = MiniUNet.from_config(cfg.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    t_fixed = torch.randint(
        0,
        forward_diffusion.schedule.timesteps,
        (x_0.shape[0],),
        device=device,
        dtype=torch.long,
    )
    noise_fixed = torch.randn_like(x_0)

    model.eval()
    with torch.no_grad():
        eval_init_loss, _, _ = compute_ddpm_loss(
            model, forward_diffusion, x_0, t=t_fixed, noise=noise_fixed
        )

    history: list[StepMetrics] = []
    log_every = max(1, iterations // 6)

    print("\n=== Experiment A: Fixed-Noise Sanity Test ===")
    print(f"Batch shape: {tuple(x_0.shape)} | Iterations: {iterations} | LR: {lr}")
    for step in range(1, iterations + 1):
        metrics = ddpm_train_step(
            model=model,
            optimizer=optimizer,
            forward_diffusion=forward_diffusion,
            x_0=x_0,
            iteration=step,
            t=t_fixed,
            noise=noise_fixed,
            grad_clip_norm=cfg.training.grad_clip_norm,
        )
        history.append(metrics)
        if step == 1 or step % log_every == 0 or step == iterations:
            mem_str = (
                f"{metrics.gpu_mem_peak_mb:.1f} MiB"
                if metrics.gpu_mem_peak_mb is not None
                else "CPU"
            )
            print(
                f"  iter {step:4d}/{iterations} | loss={metrics.loss:.6f} | "
                f"grad_norm={metrics.grad_norm:.4f} | time={metrics.iter_time_ms:.2f} ms | "
                f"peak_vram={mem_str}"
            )

    model.eval()
    with torch.no_grad():
        eval_final_loss, _, _ = compute_ddpm_loss(
            model, forward_diffusion, x_0, t=t_fixed, noise=noise_fixed
        )

    summary = {
        "initial_train_loss": history[0].loss,
        "final_train_loss": history[-1].loss,
        "eval_initial_loss": float(eval_init_loss.item()),
        "eval_final_loss": float(eval_final_loss.item()),
        "avg_iter_time_ms": sum(m.iter_time_ms for m in history) / len(history),
        "peak_gpu_mem_mb": max(
            (m.gpu_mem_peak_mb for m in history if m.gpu_mem_peak_mb is not None),
            default=0.0,
        ),
    }
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        metadata={"experiment": "fixed_noise", "iterations": iterations, **summary},
    )
    return history, summary


def run_stochastic_experiment(
    cfg: ProjectConfig,
    x_0: torch.Tensor,
    forward_diffusion: ForwardDiffusion,
    iterations: int,
    lr: float,
    checkpoint_path: Path,
) -> tuple[list[StepMetrics], dict[str, float]]:
    """Experiment B: Train on one clean batch with freshly sampled (t, epsilon) each step."""
    set_seed(cfg.training.seed + 1)
    device = x_0.device
    model = MiniUNet.from_config(cfg.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=cfg.training.weight_decay
    )

    # Fixed evaluation probe (never trained on) to measure denoising progress cleanly
    t_probe = torch.linspace(
        10,
        forward_diffusion.schedule.timesteps - 10,
        x_0.shape[0],
        device=device,
    ).long()
    noise_probe = torch.randn_like(x_0)

    model.eval()
    with torch.no_grad():
        probe_init_loss, _, _ = compute_ddpm_loss(
            model, forward_diffusion, x_0, t=t_probe, noise=noise_probe
        )

    history: list[StepMetrics] = []
    log_every = max(1, iterations // 6)

    print("\n=== Experiment B: Stochastic One-Batch Diffusion Test ===")
    print(f"Batch shape: {tuple(x_0.shape)} | Iterations: {iterations} | LR: {lr}")
    for step in range(1, iterations + 1):
        metrics = ddpm_train_step(
            model=model,
            optimizer=optimizer,
            forward_diffusion=forward_diffusion,
            x_0=x_0,
            iteration=step,
            t=None,
            noise=None,
            grad_clip_norm=cfg.training.grad_clip_norm,
        )
        history.append(metrics)
        if step == 1 or step % log_every == 0 or step == iterations:
            window = history[max(0, step - 20) : step]
            ma_loss = sum(m.loss for m in window) / len(window)
            mem_str = (
                f"{metrics.gpu_mem_peak_mb:.1f} MiB"
                if metrics.gpu_mem_peak_mb is not None
                else "CPU"
            )
            print(
                f"  iter {step:4d}/{iterations} | loss={metrics.loss:.6f} "
                f"(ma20={ma_loss:.6f}) | grad_norm={metrics.grad_norm:.4f} | "
                f"time={metrics.iter_time_ms:.2f} ms | peak_vram={mem_str}"
            )

    model.eval()
    with torch.no_grad():
        probe_final_loss, _, _ = compute_ddpm_loss(
            model, forward_diffusion, x_0, t=t_probe, noise=noise_probe
        )

    first_20_avg = sum(m.loss for m in history[:20]) / min(20, len(history))
    last_20_avg = sum(m.loss for m in history[-20:]) / min(20, len(history))

    summary = {
        "initial_train_loss": history[0].loss,
        "final_train_loss": history[-1].loss,
        "first_20_avg_loss": first_20_avg,
        "last_20_avg_loss": last_20_avg,
        "probe_initial_loss": float(probe_init_loss.item()),
        "probe_final_loss": float(probe_final_loss.item()),
        "avg_iter_time_ms": sum(m.iter_time_ms for m in history) / len(history),
        "peak_gpu_mem_mb": max(
            (m.gpu_mem_peak_mb for m in history if m.gpu_mem_peak_mb is not None),
            default=0.0,
        ),
    }
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        metadata={"experiment": "stochastic_one_batch", "iterations": iterations, **summary},
    )
    return history, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 6 one-batch overfit experiments")
    parser.add_argument("--batch-size", type=int, default=16, help="Images in single batch (8 or 16)")
    parser.add_argument("--fixed-iters", type=int, default=300, help="Iterations for Experiment A")
    parser.add_argument("--stochastic-iters", type=int, default=500, help="Iterations for Experiment B")
    parser.add_argument("--fixed-lr", type=float, default=3e-4, help="AdamW LR for Experiment A")
    parser.add_argument("--stochastic-lr", type=float, default=2e-4, help="AdamW LR for Experiment B")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = recommend_config()
    cfg.paths.ensure_dirs()
    cfg.resources.batch_size = args.batch_size

    device = torch.device(cfg.resources.device)
    checkpoints_dir = CFG_ROOT / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    train_loader, _ = create_dataloaders(cfg, download=False, horizontal_flip=False)
    clean_batch, _ = next(iter(train_loader))
    x_0 = clean_batch.to(device)

    forward_diffusion = ForwardDiffusion.from_config(cfg.diffusion).to(device)
    probe_model = MiniUNet.from_config(cfg.model)
    total_params, _ = count_parameters(probe_model)
    del probe_model

    print("=== MiniPixel AI: Milestone 6 Overfit Diagnostics ===")
    print(f"Device             : {device} (fp32, AMP disabled for numerical stability check)")
    print(f"Model parameters   : {total_params:,}")
    print(f"Single batch shape : {tuple(x_0.shape)}")

    fixed_history, fixed_summary = run_fixed_noise_experiment(
        cfg=cfg,
        x_0=x_0,
        forward_diffusion=forward_diffusion,
        iterations=args.fixed_iters,
        lr=args.fixed_lr,
        checkpoint_path=checkpoints_dir / "overfit_fixed.pt",
    )

    stoch_history, stoch_summary = run_stochastic_experiment(
        cfg=cfg,
        x_0=x_0,
        forward_diffusion=forward_diffusion,
        iterations=args.stochastic_iters,
        lr=args.stochastic_lr,
        checkpoint_path=checkpoints_dir / "overfit_stochastic.pt",
    )

    fixed_csv = save_metrics_csv(cfg.paths.logs_dir / "overfit_fixed_log.csv", fixed_history)
    stoch_csv = save_metrics_csv(cfg.paths.logs_dir / "overfit_stochastic_log.csv", stoch_history)
    curve_png = save_loss_curves_png(
        fixed_history, stoch_history, cfg.paths.logs_dir / "overfit_loss_curves.png"
    )

    summary_payload = {
        "device": str(device),
        "batch_size": args.batch_size,
        "total_params": total_params,
        "experiment_a_fixed_noise": fixed_summary,
        "experiment_b_stochastic": stoch_summary,
    }
    summary_json = cfg.paths.logs_dir / "overfit_summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\n=== Summary & Saved Artifacts ===")
    print(
        f"Exp A (Fixed-Noise) : eval {fixed_summary['eval_initial_loss']:.4f} -> "
        f"{fixed_summary['eval_final_loss']:.4f} | "
        f"peak VRAM={fixed_summary['peak_gpu_mem_mb']:.1f} MiB"
    )
    print(
        f"Exp B (Stochastic)  : ma20 {stoch_summary['first_20_avg_loss']:.4f} -> "
        f"{stoch_summary['last_20_avg_loss']:.4f} | "
        f"probe {stoch_summary['probe_initial_loss']:.4f} -> "
        f"{stoch_summary['probe_final_loss']:.4f} | "
        f"peak VRAM={stoch_summary['peak_gpu_mem_mb']:.1f} MiB"
    )
    print(f"Logs saved          : {fixed_csv}, {stoch_csv}, {summary_json}")
    print(f"Loss curves PNG     : {curve_png}")
    print(f"Checkpoints saved   : {checkpoints_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
