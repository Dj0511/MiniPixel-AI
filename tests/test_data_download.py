"""Milestone 2 tests: CIFAR-10 download, split isolation, and raw inspection."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import PathConfig  # noqa: E402
from minipixel.data import (  # noqa: E402
    inspect_raw_dataset,
    load_raw_cifar10,
    save_raw_sample_grid,
    split_train_val,
)


class TestDatasetDownload(unittest.TestCase):
    """Verify CIFAR-10 splits, raw dimensions, and sample grid export."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = PathConfig().data_dir
        cls.train_ds, cls.test_ds = load_raw_cifar10(cls.data_dir, download=True)

    def test_split_counts_and_disjoint_train_val(self) -> None:
        self.assertEqual(len(self.train_ds), 50000)
        self.assertEqual(len(self.test_ds), 10000)

        train_sub, val_sub = split_train_val(self.train_ds, val_fraction=0.1, seed=42)
        self.assertEqual(len(train_sub), 45000)
        self.assertEqual(len(val_sub), 5000)

        train_indices = set(train_sub.indices)
        val_indices = set(val_sub.indices)
        self.assertEqual(len(train_indices & val_indices), 0)
        self.assertEqual(len(train_indices | val_indices), 50000)

    def test_raw_image_properties(self) -> None:
        summary = inspect_raw_dataset(self.train_ds, self.test_ds, val_fraction=0.1, seed=42)
        self.assertEqual((summary.image_width, summary.image_height), (32, 32))
        self.assertEqual(summary.channels, 3)
        self.assertEqual(summary.raw_array_shape, (32, 32, 3))
        self.assertEqual(summary.raw_dtype, "uint8")
        self.assertEqual(summary.pixel_min, 0)
        self.assertEqual(summary.pixel_max, 255)
        self.assertEqual(len(summary.classes), 10)

    def test_save_raw_sample_grid_creates_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "raw_grid.png"
            saved = save_raw_sample_grid(self.train_ds, out_path, num_images=16, nrow=4, padding=2)
            self.assertTrue(saved.exists())
            self.assertGreater(saved.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
