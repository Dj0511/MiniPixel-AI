"""Milestone 7: Complete DDPM Training Pipeline for 16x16 CIFAR-10.

Supports:
  - Hardware benchmarking (batch sizes 16 & 32, fp32 vs AMP stability check)
  - YAML configuration (config.yaml) with CLI overrides
  - Full 45k train / 5k val loop (10k test split strictly untouched)
  - EMA shadow weights for validation and future sampling
  - Recoverable checkpoints (latest.pt, best.pt, periodic epoch_XXXX.pt)
  - Graceful Ctrl+C interrupt saving and resume from latest.pt
  - CSV logs, JSON summary, and train/val/combined loss curve PNGs

Run from the project root:
    python scripts/train.py --benchmark-only
    python scripts/train.py
    python scripts/train.py --resume
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import PROJECT_ROOT as CFG_ROOT  # noqa: E402
from minipixel.config import ProjectConfig, load_config_yaml  # noqa: E402
from minipixel.data import create_dataloaders  # noqa: E402
from minipixel.diffusion import ForwardDiffusion  # noqa: E402
from minipixel.model import MiniUNet, count_parameters  # noqa: E402
from minipixel.training import (  # noqa: E402
    BenchmarkResult,
    EpochMetrics,
    ExponentialMovingAverage,
    benchmark_batch_sizes,
    evaluate_validation,
    load_training_checkpoint,
    save_training_checkpoint,
    train_one_epoch,
)


def set_seed(seed: int) -> None:
    """Set reproducible random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_epoch_csv(path: Path, history: list[dict[str, Any]]) -> Path:
    """Write epoch-level training and validation metrics to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "epoch",
        "global_step",
        "train_loss",
        "val_loss",
        "lr",
        "epoch_duration_sec",
        "gpu_mem_allocated_mb",
        "peak_vram_mb",
        "throughput_img_per_sec",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({k: row.get(k) for k in fieldnames})
    return path


def _draw_series_plot(
    series: list[tuple[str, list[float], tuple[int, int, int]]],
    epochs: list[int],
    title: str,
    output_path: Path,
) -> Path:
    """Render one or more epoch-vs-loss series to a clean PNG chart using PIL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 760, 420
    pad_l, pad_r, pad_t, pad_b = 70, 30, 52, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    canvas = Image.new("RGB", (w, h), color=(20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad_l, 14), title, fill=(240, 240, 245))
    draw.rectangle([pad_l, pad_t, pad_l + plot_w, pad_t + plot_h], outline=(105, 110, 125))

    all_vals = [v for _, vals, _ in series for v in vals]
    if all_vals:
        y_min = max(0.0, min(all_vals) * 0.9)
        y_max = max(max(all_vals) * 1.05, y_min + 1e-4)

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            val = y_min + frac * (y_max - y_min)
            py = pad_t + plot_h - frac * plot_h
            draw.line([(pad_l, py), (pad_l + plot_w, py)], fill=(45, 48, 56), width=1)
            draw.text((10, py - 6), f"{val:.4f}", fill=(180, 185, 195))

        n = len(epochs)
        for label_idx, (name, vals, color) in enumerate(series):
            pts: list[tuple[float, float]] = []
            for i, val in enumerate(vals):
                px = pad_l + (i / max(n - 1, 1)) * plot_w
                norm_y = (val - y_min) / (y_max - y_min)
                py = pad_t + plot_h - norm_y * plot_h
                pts.append((px, py))
            if len(pts) >= 2:
                draw.line(pts, fill=color, width=3)
            elif len(pts) == 1:
                cx, cy = pts[0]
                draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=color)
            lx = pad_l + label_idx * 170
            draw.rectangle([lx, 32, lx + 14, 42], fill=color)
            draw.text((lx + 20, 30), name, fill=(220, 225, 235))

        draw.text((pad_l, pad_t + plot_h + 10), f"Epoch {epochs[0]}", fill=(180, 185, 195))
        draw.text(
            (pad_l + plot_w - 75, pad_t + plot_h + 10),
            f"Epoch {epochs[-1]}",
            fill=(180, 185, 195),
        )

    canvas.save(output_path, format="PNG")
    return output_path


def save_training_plots(logs_dir: Path, history: list[dict[str, Any]]) -> dict[str, Path]:
    """Generate training, validation, and combined loss curve PNGs."""
    epochs = [int(h["epoch"]) for h in history]
    train_losses = [float(h["train_loss"]) for h in history]
    val_losses = [float(h["val_loss"]) for h in history]

    train_png = _draw_series_plot(
        [("Train Loss", train_losses, (100, 195, 255))],
        epochs,
        "MiniPixel AI: DDPM Training Loss Curve",
        logs_dir / "train_loss_curve.png",
    )
    val_png = _draw_series_plot(
        [("Validation Loss (EMA)", val_losses, (255, 195, 100))],
        epochs,
        "MiniPixel AI: DDPM Validation Loss Curve (EMA)",
        logs_dir / "val_loss_curve.png",
    )
    combined_png = _draw_series_plot(
        [
            ("Train Loss", train_losses, (100, 195, 255)),
            ("Val Loss (EMA)", val_losses, (255, 195, 100)),
        ],
        epochs,
        "MiniPixel AI: Training vs Validation Loss",
        logs_dir / "combined_loss_curve.png",
    )
    return {
        "train_loss_curve": train_png,
        "val_loss_curve": val_png,
        "combined_loss_curve": combined_png,
    }


def write_training_artifacts(
    cfg: ProjectConfig,
    history: list[dict[str, Any]],
    best_val_loss: float,
    best_epoch: int,
    total_training_sec: float,
    total_params: int,
    interrupted: bool,
) -> dict[str, str]:
    """Persist CSV log, JSON summary, and loss plots in outputs/logs/."""
    logs_dir = cfg.paths.logs_dir
    csv_path = save_epoch_csv(logs_dir / "train_log.csv", history)
    plots = save_training_plots(logs_dir, history)

    peak_vram = max(
        (float(h["peak_vram_mb"]) for h in history if h.get("peak_vram_mb") is not None),
        default=0.0,
    )
    avg_epoch_sec = (
        sum(float(h["epoch_duration_sec"]) for h in history) / len(history)
        if history
        else 0.0
    )

    summary = {
        "completed_epochs": len(history),
        "target_epochs": cfg.training.epochs,
        "interrupted": interrupted,
        "device": cfg.resources.device,
        "batch_size": cfg.resources.batch_size,
        "use_amp": cfg.resources.use_amp,
        "num_workers": cfg.resources.num_workers,
        "learning_rate": cfg.training.learning_rate,
        "ema_decay": cfg.training.ema_decay,
        "total_params": total_params,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "final_val_loss": history[-1]["val_loss"] if history else None,
        "best_val_loss": best_val_loss if history else None,
        "best_epoch": best_epoch if history else None,
        "total_training_sec": round(total_training_sec, 2),
        "avg_epoch_duration_sec": round(avg_epoch_sec, 2),
        "peak_gpu_memory_mb": round(peak_vram, 2),
        "checkpoints": {
            "latest": str(cfg.paths.checkpoints_dir / "latest.pt"),
            "best": str(cfg.paths.checkpoints_dir / "best.pt"),
        },
    }
    summary_path = logs_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "csv": str(csv_path),
        "summary": str(summary_path),
        **{k: str(v) for k, v in plots.items()},
    }


def run_hardware_benchmark(cfg: ProjectConfig, device: torch.device) -> list[BenchmarkResult]:
    """Benchmark batch sizes 16 and 32 (fp32 and AMP stability) and save report."""
    forward = ForwardDiffusion.from_config(cfg.diffusion).to(device)
    results = benchmark_batch_sizes(
        model_factory=lambda: MiniUNet.from_config(cfg.model),
        forward_diffusion=forward,
        device=device,
        batch_sizes=(16, 32),
    )

    print("\n=== Hardware Benchmark (16x16 CIFAR-10 DDPM) ===")
    print("Batch | Precision | Stable |  Step ms | Img/sec | Peak VRAM | Est Epoch | Est 50 Ep")
    print("-" * 86)
    for res in results:
        prec = "fp16-AMP" if res.use_amp else "fp32    "
        vram = f"{res.peak_vram_mb:6.1f} MiB" if res.peak_vram_mb is not None else "   CPU   "
        print(
            f"{res.batch_size:5d} | {prec}  | {str(res.stable):<6s} | "
            f"{res.avg_step_ms:8.2f} | {res.throughput_img_per_sec:7.1f} | "
            f"{vram} | {res.est_epoch_sec:7.1f} s | {res.est_50_epochs_min:7.1f} m"
        )

    bench_path = cfg.paths.logs_dir / "hardware_benchmark.json"
    bench_path.parent.mkdir(parents=True, exist_ok=True)
    bench_path.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    print(f"Saved benchmark report: {bench_path}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MiniPixel AI 16x16 DDPM")
    parser.add_argument(
        "--config",
        type=Path,
        default=CFG_ROOT / "config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override total target epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision (AMP) on CUDA")
    parser.add_argument("--no-amp", action="store_true", help="Force float32 training")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from outputs/checkpoints/latest.pt",
    )
    parser.add_argument(
        "--resume-path",
        type=Path,
        default=None,
        help="Resume from a specific checkpoint file",
    )
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        help="Run batch 16/32 + AMP stability benchmark and exit",
    )
    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
        help="Skip pre-training hardware benchmark",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=350,
        help="Print running train loss every N batches (0 to disable mid-epoch prints)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config_yaml(args.config) if args.config.exists() else ProjectConfig()
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.resources.batch_size = args.batch_size
    if args.amp:
        cfg.resources.use_amp = True
    if args.no_amp:
        cfg.resources.use_amp = False

    cfg.paths.ensure_dirs()
    device = torch.device(cfg.resources.device)
    if device.type != "cuda":
        cfg.resources.use_amp = False
        cfg.resources.pin_memory = False

    if args.benchmark_only:
        run_hardware_benchmark(cfg, device)
        return 0

    if not args.skip_benchmark and not (args.resume or args.resume_path):
        run_hardware_benchmark(cfg, device)

    set_seed(cfg.training.seed)
    train_loader, val_loader = create_dataloaders(cfg, download=False)
    forward_diffusion = ForwardDiffusion.from_config(cfg.diffusion).to(device)
    model = MiniUNet.from_config(cfg.model).to(device)
    ema = ExponentialMovingAverage(model, decay=cfg.training.ema_decay)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    amp_enabled = bool(cfg.resources.use_amp and device.type == "cuda")
    scaler: Optional[torch.amp.GradScaler] = (
        torch.amp.GradScaler("cuda") if amp_enabled else None
    )

    total_params, _ = count_parameters(model)
    latest_ckpt = cfg.paths.checkpoints_dir / "latest.pt"
    best_ckpt = cfg.paths.checkpoints_dir / "best.pt"

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, Any]] = []

    resume_target = args.resume_path or (latest_ckpt if args.resume else None)
    if resume_target is not None:
        state = load_training_checkpoint(
            resume_target,
            model=model,
            ema=ema,
            optimizer=optimizer,
            scaler=scaler,
            map_location=device,
            restore_rng=True,
        )
        start_epoch = state["epoch"] + 1
        global_step = state["global_step"]
        best_val_loss = state["best_val_loss"]
        history = state["history"]
        if history:
            best_row = min(history, key=lambda r: float(r["val_loss"]))
            best_epoch = int(best_row["epoch"])
        print(
            f"Resumed from {resume_target} at epoch {state['epoch']} "
            f"(global_step={global_step}, best_val_loss={best_val_loss:.6f})"
        )

    print("\n=== MiniPixel AI: Training Configuration ===")
    print(f"Device             : {device} (use_amp={amp_enabled})")
    print(f"Train / Val splits : {len(train_loader.dataset)} / {len(val_loader.dataset)} (test untouched)")
    print(f"Batch size         : {cfg.resources.batch_size} | num_workers={cfg.resources.num_workers}")
    print(f"Model parameters   : {total_params:,}")
    print(f"Epochs             : {start_epoch} -> {cfg.training.epochs}")
    print(f"Optimizer          : AdamW (lr={cfg.training.learning_rate}, wd={cfg.training.weight_decay})")
    print(f"EMA decay          : {cfg.training.ema_decay}")

    train_start = time.perf_counter()
    interrupted = False
    last_completed_epoch = start_epoch - 1

    try:
        for epoch in range(start_epoch, cfg.training.epochs + 1):
            epoch_t0 = time.perf_counter()
            train_loss, global_step, mem_alloc_mb, peak_vram_mb, throughput = train_one_epoch(
                model=model,
                ema=ema,
                optimizer=optimizer,
                forward_diffusion=forward_diffusion,
                train_loader=train_loader,
                device=device,
                epoch=epoch,
                global_step=global_step,
                grad_clip_norm=cfg.training.grad_clip_norm,
                use_amp=amp_enabled,
                scaler=scaler,
                log_interval=args.log_interval,
            )

            val_loss = evaluate_validation(
                ema_model=ema.ema_model,
                forward_diffusion=forward_diffusion,
                val_loader=val_loader,
                device=device,
                seed=cfg.data.seed,
                use_amp=amp_enabled,
            )
            epoch_duration = time.perf_counter() - epoch_t0
            current_lr = float(optimizer.param_groups[0]["lr"])

            row = asdict(
                EpochMetrics(
                    epoch=epoch,
                    global_step=global_step,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    lr=current_lr,
                    epoch_duration_sec=round(epoch_duration, 3),
                    gpu_mem_allocated_mb=round(mem_alloc_mb, 2) if mem_alloc_mb is not None else None,
                    peak_vram_mb=round(peak_vram_mb, 2) if peak_vram_mb is not None else None,
                    throughput_img_per_sec=round(throughput, 1),
                )
            )
            history.append(row)
            last_completed_epoch = epoch

            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                best_epoch = epoch

            save_training_checkpoint(
                latest_ckpt,
                model=model,
                ema=ema,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                best_val_loss=best_val_loss,
                config_dict=cfg.to_dict(),
                history=history,
                scaler=scaler,
            )
            if is_best:
                save_training_checkpoint(
                    best_ckpt,
                    model=model,
                    ema=ema,
                    optimizer=optimizer,
                    epoch=epoch,
                    global_step=global_step,
                    best_val_loss=best_val_loss,
                    config_dict=cfg.to_dict(),
                    history=history,
                    scaler=scaler,
                )
            if (
                cfg.training.checkpoint_interval_epochs > 0
                and epoch % cfg.training.checkpoint_interval_epochs == 0
            ):
                periodic_path = cfg.paths.checkpoints_dir / f"epoch_{epoch:04d}.pt"
                save_training_checkpoint(
                    periodic_path,
                    model=model,
                    ema=ema,
                    optimizer=optimizer,
                    epoch=epoch,
                    global_step=global_step,
                    best_val_loss=best_val_loss,
                    config_dict=cfg.to_dict(),
                    history=history,
                    scaler=scaler,
                )

            write_training_artifacts(
                cfg=cfg,
                history=history,
                best_val_loss=best_val_loss,
                best_epoch=best_epoch,
                total_training_sec=time.perf_counter() - train_start,
                total_params=total_params,
                interrupted=False,
            )

            vram_str = f"{peak_vram_mb:.1f} MiB" if peak_vram_mb is not None else "CPU"
            best_tag = " *BEST*" if is_best else ""
            print(
                f"Epoch {epoch:3d}/{cfg.training.epochs} | train_loss={train_loss:.6f} | "
                f"val_loss={val_loss:.6f}{best_tag} | time={epoch_duration:.1f}s | "
                f"speed={throughput:.1f} img/s | peak_vram={vram_str}"
            )

    except KeyboardInterrupt:
        interrupted = True
        print("\n[Interrupted] Saving recovery checkpoint and logs before exit...")
        save_training_checkpoint(
            latest_ckpt,
            model=model,
            ema=ema,
            optimizer=optimizer,
            epoch=last_completed_epoch,
            global_step=global_step,
            best_val_loss=best_val_loss,
            config_dict=cfg.to_dict(),
            history=history,
            scaler=scaler,
        )

    total_elapsed = time.perf_counter() - train_start
    artifacts = write_training_artifacts(
        cfg=cfg,
        history=history,
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
        total_training_sec=total_elapsed,
        total_params=total_params,
        interrupted=interrupted,
    )

    print("\n=== Training Summary ===")
    print(f"Completed epochs   : {len(history)} / {cfg.training.epochs}")
    if history:
        print(f"Final train loss   : {history[-1]['train_loss']:.6f}")
        print(f"Final val loss     : {history[-1]['val_loss']:.6f}")
        print(f"Best val loss      : {best_val_loss:.6f} (epoch {best_epoch})")
    print(f"Total time         : {total_elapsed / 60.0:.2f} min ({total_elapsed:.1f}s)")
    print(f"Checkpoints        : {latest_ckpt}, {best_ckpt}")
    print(f"Logs & plots       : {artifacts['summary']}")
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
