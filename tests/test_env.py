"""Milestone 1 tests: hardware inspection and resource profile selection."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import HardwareInfo, PathConfig, inspect_hardware, recommend_config  # noqa: E402


class TestEnvironmentConfig(unittest.TestCase):
    """Verify hardware detection and hardware-aware configuration presets."""

    def test_inspect_hardware_returns_valid_fields(self) -> None:
        hw = inspect_hardware()
        self.assertGreaterEqual(hw.cpu_logical_cores, 1)
        self.assertTrue(len(hw.python_version) > 0)
        self.assertTrue(len(hw.os_name) > 0)

    def test_recommend_config_for_4gb_cuda_gpu(self) -> None:
        mock_hw = HardwareInfo(
            python_version="3.12.7",
            python_executable="python",
            os_name="Windows-11",
            cpu_logical_cores=12,
            ram_total_gb=7.35,
            ram_available_gb=1.5,
            torch_installed=True,
            torch_version="2.6.0+cu126",
            cuda_available=True,
            cuda_version="12.6",
            gpu_count=1,
            gpu_name="NVIDIA GeForce RTX 3050 Laptop GPU",
            gpu_vram_mb=4096,
            nvidia_driver_gpu_name="NVIDIA GeForce RTX 3050 Laptop GPU",
            nvidia_driver_vram_mb=4096,
        )
        cfg = recommend_config(mock_hw)
        self.assertEqual(cfg.resources.profile_name, "cuda_4gb_compact")
        self.assertEqual(cfg.resources.device, "cuda")
        self.assertEqual(cfg.resources.batch_size, 64)
        self.assertEqual(cfg.resources.num_workers, 0)
        self.assertTrue(cfg.resources.pin_memory)
        self.assertTrue(cfg.resources.use_amp)
        self.assertEqual(cfg.data.image_size, 16)
        self.assertEqual(cfg.data.channels, 3)

    def test_recommend_config_cpu_fallback(self) -> None:
        mock_hw = HardwareInfo(
            python_version="3.12.7",
            python_executable="python",
            os_name="Linux",
            cpu_logical_cores=4,
            ram_total_gb=8.0,
            ram_available_gb=4.0,
            torch_installed=True,
            torch_version="2.6.0",
            cuda_available=False,
            cuda_version=None,
            gpu_count=0,
            gpu_name=None,
            gpu_vram_mb=None,
            nvidia_driver_gpu_name=None,
            nvidia_driver_vram_mb=None,
        )
        cfg = recommend_config(mock_hw)
        self.assertEqual(cfg.resources.profile_name, "cpu_fallback")
        self.assertEqual(cfg.resources.device, "cpu")
        self.assertEqual(cfg.resources.batch_size, 32)
        self.assertFalse(cfg.resources.use_amp)
        self.assertFalse(cfg.resources.pin_memory)

    def test_paths_are_relative_to_project_root(self) -> None:
        paths = PathConfig()
        self.assertEqual(paths.data_dir, PROJECT_ROOT / "data")
        self.assertEqual(paths.generated_dir, PROJECT_ROOT / "outputs" / "samples" / "generated")


if __name__ == "__main__":
    unittest.main()
