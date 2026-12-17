"""Milestone 10: Evaluate MiniPixel AI across saved training checkpoints.

Tracks training/validation losses, model parameter count, checkpoint size,
inference speed, peak GPU VRAM, and generates fixed-seed sample grids across
checkpoints into outputs/samples/ and outputs/logs/evaluation_report.json.

Run from the project root:
    python scripts/evaluate.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import PROJECT_ROOT as CFG_ROOT  # noqa: E402
from minipixel.config import ProjectConfig, load_config_yaml  # noqa: E402
from minipixel.evaluation import discover_checkpoints, evaluate_checkpoints  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MiniPixel AI checkpoints")
    parser.add_argument(
        "--config",
        type=Path,
        default=CFG_ROOT / "config.yaml",
        help="Path to YAML config",
    )
    parser.add_argument("--num-samples", type=int, default=16, help="Samples per checkpoint")
    parser.add_argument("--nrow", type=int, default=4, help="Grid columns per checkpoint")
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Sampling steps (defaults to full 1000)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Fixed sampling seed")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config_yaml(args.config) if args.config.exists() else ProjectConfig()
    device = torch.device(cfg.resources.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    checkpoints = discover_checkpoints(cfg.paths.checkpoints_dir)
    if not checkpoints:
        print(f"No checkpoints found in {cfg.paths.checkpoints_dir}")
        return 1

    report = evaluate_checkpoints(
        cfg=cfg,
        checkpoint_paths=checkpoints,
        device=device,
        num_samples=args.num_samples,
        nrow=args.nrow,
        num_steps=args.num_steps,
        seed=args.seed,
    )

    print("=== MiniPixel AI: Cross-Checkpoint Evaluation ===")
    print(f"Device       : {report['device']} | Steps: {report['sampling_steps']}")
    print(
        "Checkpoint     | Epoch | Train Loss |  Val Loss |   Params  | Size (MiB) | "
        "Time (s) | Peak VRAM | Sample Std"
    )
    print("-" * 102)
    for row in report["checkpoints"]:
        tr = f"{row['train_loss']:.6f}" if row["train_loss"] is not None else "   N/A   "
        va = f"{row['val_loss']:.6f}" if row["val_loss"] is not None else "   N/A   "
        vr = f"{row['peak_vram_mb']:6.2f} MiB" if row["peak_vram_mb"] is not None else "   CPU   "
        ep = f"{row['epoch']:5d}" if row["epoch"] is not None else "  N/A"
        print(
            f"{row['checkpoint_name']:<14s} | {ep} | {tr} | {va} | "
            f"{row['total_params']:9,d} | {row['checkpoint_size_mb']:10.2f} | "
            f"{row['inference_time_sec']:8.2f} | {vr} | {row['sample_std']:10.4f}"
        )

    print(f"\nProgression grid : {report['progression_grid']}")
    print(f"JSON report      : {report['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
