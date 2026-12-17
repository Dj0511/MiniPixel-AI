"""Milestone 3: Inspect 16x16 preprocessed tensors, DataLoaders, and visualizations.

Run from the project root:
    python scripts/inspect_tensors.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import recommend_config  # noqa: E402
from minipixel.data import (  # noqa: E402
    build_image_transform,
    create_dataloaders,
    load_raw_cifar10,
    save_32_vs_16_comparison,
    save_tensor_grid,
)


def main() -> int:
    """Create 16x16 DataLoaders, inspect tensor statistics, and save visual grids."""
    cfg = recommend_config()
    cfg.paths.ensure_dirs()

    train_loader, val_loader = create_dataloaders(cfg, download=False, horizontal_flip=False)
    batch_images, batch_labels = next(iter(train_loader))
    val_images, _ = next(iter(val_loader))

    # Inspect a concrete single image transformation for educational clarity
    raw_train, _ = load_raw_cifar10(cfg.paths.data_dir, download=False)
    raw_img, raw_label = raw_train[0]
    raw_arr = np.asarray(raw_img)
    transform = build_image_transform(image_size=cfg.data.image_size, horizontal_flip=False)
    proc_tensor = transform(raw_img)

    grid_16_path = save_tensor_grid(
        batch_images[:64],
        cfg.paths.samples_dir / "cifar10_16x16_grid.png",
        nrow=8,
        padding=2,
    )
    cmp_path = save_32_vs_16_comparison(
        raw_train,
        transform,
        cfg.paths.samples_dir / "cifar10_32_vs_16_comparison.png",
        num_images=8,
        seed=cfg.data.seed,
    )

    print("=== MiniPixel AI: 16x16 Tensor & DataLoader Inspection ===")
    print(f"Hardware profile       : {cfg.resources.profile_name} (device={cfg.resources.device})")
    print(f"Batch size             : {cfg.resources.batch_size}")
    print(f"Num workers            : {cfg.resources.num_workers}")
    print(f"Pin memory             : {cfg.resources.pin_memory}")
    print(f"Train samples / batches: {len(train_loader.dataset)} / {len(train_loader)}")
    print(f"Val samples / batches  : {len(val_loader.dataset)} / {len(val_loader)}")
    print(f"Train batch shape      : {tuple(batch_images.shape)} (B, C, H, W)")
    print(f"Val batch shape        : {tuple(val_images.shape)} (B, C, H, W)")
    print(f"Label batch shape      : {tuple(batch_labels.shape)}")
    print(f"Single tensor shape    : {tuple(proc_tensor.shape)} (C, H, W)")
    print(f"Tensor dtype           : {batch_images.dtype}")
    print(
        f"Batch pixel range      : [{batch_images.min().item():.4f}, "
        f"{batch_images.max().item():.4f}]"
    )
    print(
        f"Batch mean / std       : {batch_images.mean().item():.4f} / "
        f"{batch_images.std().item():.4f}"
    )
    print("\n--- Example Pixel (Sample 0, Top-Left Corner) ---")
    print(f"Class                  : {raw_train.classes[raw_label]}")
    print(f"Raw 32x32 RGB (0,0)    : {raw_arr[0, 0].tolist()} (uint8 in [0, 255])")
    print(
        "Processed 16x16 (0,0)  : "
        f"{[round(float(v), 4) for v in proc_tensor[:, 0, 0]]} (float32 in [-1, 1])"
    )
    print(f"\nSaved 16x16 grid       : {grid_16_path}")
    print(f"Saved 32 vs 16 figure  : {cmp_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
