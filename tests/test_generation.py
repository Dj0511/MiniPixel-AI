"""Milestone 9 tests: checkpoint loading, batched generation, and exact 16x16 PNG export."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import DiffusionConfig, ModelConfig, ProjectConfig  # noqa: E402
from minipixel.generation import generate_from_checkpoint, save_generated_outputs  # noqa: E402
from minipixel.model import MiniUNet  # noqa: E402
from minipixel.training import ExponentialMovingAverage, save_training_checkpoint  # noqa: E402


class TestGeneration(unittest.TestCase):
    """Verify Milestone 9 generation pipeline and exact 16x16 RGB PNG preservation."""

    def test_generate_from_checkpoint_exports_exact_16x16_pngs_and_grid(self) -> None:
        cfg = ProjectConfig(
            model=ModelConfig(
                base_channels=16,
                channel_mults=(1, 2),
                num_res_blocks=1,
                time_embed_dim=32,
                dropout=0.0,
            ),
            diffusion=DiffusionConfig(timesteps=40),
        )

        model = MiniUNet.from_config(cfg.model)
        ema = ExponentialMovingAverage(model, decay=0.99)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ckpt_path = tmp / "best.pt"
            out_dir = tmp / "generated"

            save_training_checkpoint(
                ckpt_path,
                model=model,
                ema=ema,
                optimizer=optimizer,
                epoch=3,
                global_step=300,
                best_val_loss=0.05,
                config_dict=cfg.to_dict(),
                history=[],
            )

            summary = generate_from_checkpoint(
                cfg=cfg,
                checkpoint_path=ckpt_path,
                output_dir=out_dir,
                device=torch.device("cpu"),
                num_images=5,
                batch_size=2,
                nrow=3,
                num_steps=10,
                seed=42,
                use_ema=True,
            )

            self.assertTrue(summary.used_ema)
            self.assertEqual(summary.checkpoint_epoch, 3)
            self.assertEqual(summary.num_images, 5)
            self.assertEqual(len(summary.individual_paths), 5)

            for path_str in summary.individual_paths:
                p = Path(path_str)
                self.assertTrue(p.exists())
                with Image.open(p) as im:
                    self.assertEqual(im.size, (16, 16))
                    self.assertEqual(im.mode, "RGB")

            grid_path = Path(summary.grid_path)
            self.assertTrue(grid_path.exists())
            with Image.open(grid_path) as grid:
                # 3 cols * 16px + 4 * 2px = 56; 2 rows * 16px + 3 * 2px = 38
                self.assertEqual(grid.size, (56, 38))
                self.assertEqual(grid.mode, "RGB")

    def test_missing_checkpoint_raises_file_not_found(self) -> None:
        cfg = ProjectConfig()
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                generate_from_checkpoint(
                    cfg=cfg,
                    checkpoint_path=Path(tmpdir) / "missing.pt",
                    output_dir=Path(tmpdir) / "out",
                    device=torch.device("cpu"),
                )

    def test_save_generated_outputs_preserves_resolution(self) -> None:
        tensors = torch.linspace(-1.0, 1.0, steps=4 * 3 * 16 * 16).reshape(4, 3, 16, 16)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            grid_path, files = save_generated_outputs(tensors, out_dir, nrow=2, padding=2)
            self.assertEqual(len(files), 4)
            with Image.open(files[0]) as im:
                self.assertEqual(im.size, (16, 16))
                self.assertEqual(im.mode, "RGB")
            with Image.open(grid_path) as g:
                self.assertEqual(g.size, (38, 38))


if __name__ == "__main__":
    unittest.main()
