"""Milestone 3 tests: 16x16 resizing, [-1, 1] normalization, and DataLoaders."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import HardwareInfo, recommend_config  # noqa: E402
from minipixel.data import (  # noqa: E402
    build_image_transform,
    create_dataloaders,
    denormalize_to_01,
    load_raw_cifar10,
    save_32_vs_16_comparison,
    save_tensor_grid,
    tensor_to_pil,
)


class TestPreprocessing(unittest.TestCase):
    """Verify 16x16 tensor shapes, dtypes, [-1, 1] range, and DataLoaders."""

    def test_transform_shape_dtype_and_range(self) -> None:
        transform = build_image_transform(image_size=16, horizontal_flip=False)

        black = Image.new("RGB", (32, 32), color=(0, 0, 0))
        white = Image.new("RGB", (32, 32), color=(255, 255, 255))
        mid = Image.new("RGB", (32, 32), color=(128, 128, 128))

        t_black = transform(black)
        t_white = transform(white)
        t_mid = transform(mid)

        for tensor in (t_black, t_white, t_mid):
            self.assertEqual(tuple(tensor.shape), (3, 16, 16))
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertGreaterEqual(float(tensor.min()), -1.0)
            self.assertLessEqual(float(tensor.max()), 1.0)

        self.assertTrue(torch.allclose(t_black, torch.full((3, 16, 16), -1.0), atol=1e-6))
        self.assertTrue(torch.allclose(t_white, torch.full((3, 16, 16), 1.0), atol=1e-6))
        expected_mid = (128.0 / 255.0 - 0.5) / 0.5
        self.assertTrue(torch.allclose(t_mid, torch.full((3, 16, 16), expected_mid), atol=1e-5))

    def test_denormalize_and_pil_roundtrip(self) -> None:
        transform = build_image_transform(image_size=16)
        arr = np.full((32, 32, 3), 200, dtype=np.uint8)
        pil_in = Image.fromarray(arr, mode="RGB")

        tensor = transform(pil_in)
        restored_01 = denormalize_to_01(tensor)
        self.assertGreaterEqual(float(restored_01.min()), 0.0)
        self.assertLessEqual(float(restored_01.max()), 1.0)

        pil_out = tensor_to_pil(tensor)
        self.assertEqual(pil_out.size, (16, 16))
        self.assertEqual(pil_out.mode, "RGB")

    def test_dataloaders_produce_expected_batches(self) -> None:
        mock_hw = HardwareInfo(
            python_version="3.12.7",
            python_executable="python",
            os_name="Windows-11",
            cpu_logical_cores=12,
            ram_total_gb=7.35,
            ram_available_gb=1.0,
            torch_installed=True,
            torch_version="2.14.1+cu126",
            cuda_available=True,
            cuda_version="12.6",
            gpu_count=1,
            gpu_name="NVIDIA GeForce RTX 3050 Laptop GPU",
            gpu_vram_mb=4096,
            nvidia_driver_gpu_name="NVIDIA GeForce RTX 3050 Laptop GPU",
            nvidia_driver_vram_mb=4096,
        )
        cfg = recommend_config(mock_hw)
        train_loader, val_loader = create_dataloaders(cfg, download=False)

        self.assertEqual(len(train_loader.dataset), 45000)
        self.assertEqual(len(val_loader.dataset), 5000)
        self.assertEqual(train_loader.num_workers, 0)

        images, labels = next(iter(train_loader))
        self.assertEqual(tuple(images.shape), (cfg.resources.batch_size, 3, 16, 16))
        self.assertEqual(images.dtype, torch.float32)
        self.assertGreaterEqual(float(images.min()), -1.0)
        self.assertLessEqual(float(images.max()), 1.0)
        self.assertEqual(tuple(labels.shape), (cfg.resources.batch_size,))

        val_images, _ = next(iter(val_loader))
        self.assertEqual(tuple(val_images.shape), (cfg.resources.batch_size, 3, 16, 16))

    def test_visualizations_export_valid_pngs(self) -> None:
        cfg = recommend_config()
        raw_train, _ = load_raw_cifar10(cfg.paths.data_dir, download=False)
        transform = build_image_transform(image_size=16)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            batch = torch.stack([transform(raw_train[i][0]) for i in range(16)])
            grid_path = save_tensor_grid(batch, tmp / "grid16.png", nrow=4, padding=2)
            cmp_path = save_32_vs_16_comparison(
                raw_train, transform, tmp / "cmp.png", num_images=4, seed=42
            )

            self.assertTrue(grid_path.exists())
            self.assertGreater(grid_path.stat().st_size, 0)
            self.assertTrue(cmp_path.exists())
            self.assertGreater(cmp_path.stat().st_size, 0)

            # Verify exact native grid dimensions: 4 tiles * 16px + 5 * 2px padding = 74x74
            with Image.open(grid_path) as im:
                self.assertEqual(im.size, (74, 74))
                self.assertEqual(im.mode, "RGB")


if __name__ == "__main__":
    unittest.main()
