"""Milestone 9: Generate 16x16 RGB images from a trained MiniPixel AI checkpoint.

Outputs individual 16x16 PNGs (sample_0001.png, ...) and a native-resolution grid
(generated_grid.png) into outputs/samples/generated/ without upscaling.

Run from the project root:
    python generate.py
    python generate.py --num-images 64 --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import ProjectConfig, load_config_yaml  # noqa: E402
from minipixel.generation import generate_from_checkpoint  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 16x16 RGB PNG images from a trained DDPM checkpoint"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to trained checkpoint (defaults to outputs/checkpoints/best.pt)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save generated PNGs (defaults to outputs/samples/generated)",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=64,
        help="Number of 16x16 images to generate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Sampling batch size",
    )
    parser.add_argument(
        "--nrow",
        type=int,
        default=8,
        help="Number of columns in generated_grid.png",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Number of reverse diffusion steps (default: full 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for initial noise and reverse sampling",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=("cpu", "cuda"),
        help="Override compute device",
    )
    parser.add_argument(
        "--no-ema",
        action="store_true",
        help="Use raw model weights instead of EMA weights",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config_yaml(args.config) if args.config.exists() else ProjectConfig()
    cfg.paths.ensure_dirs()

    device_str = args.device or cfg.resources.device
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    checkpoint_path = args.checkpoint or (cfg.paths.checkpoints_dir / "best.pt")
    output_dir = args.output_dir or cfg.paths.generated_dir

    summary = generate_from_checkpoint(
        cfg=cfg,
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        device=device,
        num_images=args.num_images,
        batch_size=args.batch_size,
        nrow=args.nrow,
        num_steps=args.num_steps,
        seed=args.seed,
        use_ema=not args.no_ema,
    )

    meta_path = output_dir / "generation_summary.json"
    meta_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")

    print("=== MiniPixel AI: Image Generation Complete ===")
    print(f"Checkpoint      : {summary.checkpoint_path} (epoch={summary.checkpoint_epoch})")
    print(f"Weights used    : {'EMA' if summary.used_ema else 'raw model'}")
    print(f"Device          : {summary.device}")
    print(f"Sampling steps  : {summary.sampling_steps}")
    print(f"Images generated: {summary.num_images} ({summary.image_size}x{summary.image_size} RGB)")
    print(f"Inference time  : {summary.inference_time_sec:.2f} s")
    if summary.peak_vram_mb is not None:
        print(f"Peak GPU VRAM   : {summary.peak_vram_mb:.2f} MiB")
    print(f"Grid PNG        : {summary.grid_path}")
    print(f"First PNG       : {summary.individual_paths[0]}")
    print(f"Last PNG        : {summary.individual_paths[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
