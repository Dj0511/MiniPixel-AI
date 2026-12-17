"""Milestone 8: Inspect DDPM reverse diffusion sampling trajectory.

Loads trained EMA weights from outputs/checkpoints/best.pt, starts from pure
Gaussian noise, runs full reverse diffusion, and saves a trajectory strip in
outputs/samples/reverse_diffusion_steps.png.

Run from the project root:
    python scripts/inspect_reverse_diffusion.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import PROJECT_ROOT as CFG_ROOT  # noqa: E402
from minipixel.config import ProjectConfig, load_config_yaml  # noqa: E402
from minipixel.data import tensor_to_pil  # noqa: E402
from minipixel.diffusion import ReverseDiffusion  # noqa: E402
from minipixel.model import MiniUNet  # noqa: E402
from minipixel.training import ExponentialMovingAverage, load_training_checkpoint  # noqa: E402

TRAJECTORY_STEPS = (999, 750, 500, 250, 100, 50, 0)


def save_reverse_trajectory_strip(
    snapshots: dict[int, torch.Tensor],
    steps: tuple[int, ...],
    output_path: Path,
    num_rows: int = 4,
) -> Path:
    """Save a multi-sample visualization of reverse diffusion denoising from noise to image."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_steps = [s for s in steps if s in snapshots]
    sample_count = min(num_rows, snapshots[ordered_steps[0]].shape[0])

    cell = 96
    pad = 10
    header_h = 34
    label_h = 24
    left_margin = 76
    canvas_w = left_margin + len(ordered_steps) * (cell + pad) + pad
    canvas_h = header_h + label_h + sample_count * (cell + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(20, 22, 26))
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (pad, 8),
        "Reverse Diffusion Trajectory: Pure Noise (t=999) -> Generated 16x16 RGB (t=0)",
        fill=(240, 240, 245),
    )

    for col, step in enumerate(ordered_steps):
        x = left_margin + col * (cell + pad)
        draw.text((x, header_h), f"t = {step}", fill=(185, 220, 255))

    for row in range(sample_count):
        y = header_h + label_h + row * (cell + pad)
        draw.text((pad, y + cell // 2 - 6), f"Sample {row + 1}", fill=(215, 215, 225))
        for col, step in enumerate(ordered_steps):
            x = left_margin + col * (cell + pad)
            pil_16 = tensor_to_pil(snapshots[step][row])
            canvas.paste(pil_16.resize((cell, cell), Image.Resampling.NEAREST), (x, y))

    canvas.save(output_path, format="PNG")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect reverse diffusion trajectory")
    parser.add_argument(
        "--config",
        type=Path,
        default=CFG_ROOT / "config.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path (defaults to outputs/checkpoints/best.pt)",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Sampling steps (default: full T=1000)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling RNG seed")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config_yaml(args.config) if args.config.exists() else ProjectConfig()
    cfg.paths.ensure_dirs()
    device = torch.device(cfg.resources.device)

    ckpt_path = args.checkpoint or (cfg.paths.checkpoints_dir / "best.pt")
    model = MiniUNet.from_config(cfg.model).to(device)
    ema = ExponentialMovingAverage(model, decay=cfg.training.ema_decay)

    epoch = 0
    if ckpt_path.exists():
        meta = load_training_checkpoint(
            ckpt_path,
            model=model,
            ema=ema,
            map_location=device,
            restore_rng=False,
        )
        epoch = meta["epoch"]
        eval_model = ema.ema_model
        print(f"Loaded EMA weights from {ckpt_path} (epoch={epoch}, best_val_loss={meta['best_val_loss']:.6f})")
    else:
        eval_model = model
        print(f"[Warning] Checkpoint not found at {ckpt_path}; running with untrained weights.")

    sampler = ReverseDiffusion.from_config(cfg.diffusion).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    samples, snapshots = sampler.sample(
        model=eval_model,
        shape=(4, 3, cfg.data.image_size, cfg.data.image_size),
        device=device,
        num_steps=args.num_steps,
        clip_denoised=True,
        seed=args.seed,
        capture_steps=set(TRAJECTORY_STEPS),
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_sec = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else None
    )

    out_path = save_reverse_trajectory_strip(
        snapshots=snapshots,
        steps=TRAJECTORY_STEPS,
        output_path=cfg.paths.samples_dir / "reverse_diffusion_steps.png",
        num_rows=4,
    )

    print("\n=== MiniPixel AI: Reverse Diffusion Trajectory ===")
    print(f"Device            : {device}")
    print(f"Sampling steps    : {args.num_steps or cfg.diffusion.timesteps}")
    print(f"Output shape      : {tuple(samples.shape)} (dtype={samples.dtype})")
    print(f"Output range      : [{samples.min().item():.4f}, {samples.max().item():.4f}]")
    print(f"Inference time    : {elapsed_sec:.2f} s")
    if peak_vram_mb is not None:
        print(f"Peak GPU VRAM     : {peak_vram_mb:.2f} MiB")
    print(f"Saved trajectory  : {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
