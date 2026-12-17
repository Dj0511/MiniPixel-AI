"""Milestone 2: Download CIFAR-10 and inspect raw dataset properties.

Run from the project root:
    python scripts/inspect_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import ProjectConfig  # noqa: E402
from minipixel.data import (  # noqa: E402
    inspect_raw_dataset,
    load_raw_cifar10,
    save_raw_sample_grid,
)


def main() -> int:
    """Download CIFAR-10 to data/, print raw dataset statistics, and save a sample grid."""
    cfg = ProjectConfig()
    cfg.paths.ensure_dirs()

    print(f"Loading CIFAR-10 into: {cfg.paths.data_dir}")
    train_ds, test_ds = load_raw_cifar10(cfg.paths.data_dir, download=True)
    summary = inspect_raw_dataset(
        train_ds,
        test_ds,
        val_fraction=cfg.data.val_fraction,
        seed=cfg.data.seed,
    )

    grid_path = save_raw_sample_grid(
        train_ds,
        cfg.paths.samples_dir / "cifar10_raw_grid.png",
        num_images=64,
        nrow=8,
        seed=cfg.data.seed,
    )

    print("\n=== MiniPixel AI: Raw CIFAR-10 Inspection ===")
    print(f"Train split total      : {summary.train_total}")
    print(f"  -> Train subset      : {summary.train_split_count}")
    print(f"  -> Validation subset : {summary.val_split_count}")
    print(f"Test split (held out)  : {summary.test_count}")
    print(f"Raw image dimensions   : {summary.image_width}x{summary.image_height}")
    print(f"Color channels         : {summary.channels} (RGB)")
    print(f"Raw NumPy array shape  : {summary.raw_array_shape} (H, W, C)")
    print(f"Raw pixel dtype        : {summary.raw_dtype}")
    print(f"Raw pixel range        : [{summary.pixel_min}, {summary.pixel_max}]")
    print(f"Classes ({len(summary.classes)})          : {', '.join(summary.classes)}")
    print(f"Saved raw sample grid  : {grid_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
