"""Milestone 10 tests: cross-checkpoint evaluation, metrics reporting, and documentation."""

from __future__ import annotations

import json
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
from minipixel.evaluation import discover_checkpoints, evaluate_checkpoints  # noqa: E402
from minipixel.model import MiniUNet  # noqa: E402
from minipixel.training import ExponentialMovingAverage, save_training_checkpoint  # noqa: E402


class TestEvaluationAndDocs(unittest.TestCase):
    """Verify Milestone 10 evaluation report, progression grid, and docs completeness."""

    def test_evaluate_checkpoints_produces_report_and_progression_grid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = ProjectConfig(
                model=ModelConfig(
                    base_channels=16,
                    channel_mults=(1, 2),
                    num_res_blocks=1,
                    time_embed_dim=32,
                    dropout=0.0,
                ),
                diffusion=DiffusionConfig(timesteps=30),
            )
            cfg.paths.checkpoints_dir = tmp / "checkpoints"
            cfg.paths.samples_dir = tmp / "samples"
            cfg.paths.generated_dir = tmp / "samples" / "generated"
            cfg.paths.logs_dir = tmp / "logs"
            cfg.paths.ensure_dirs()

            model = MiniUNet.from_config(cfg.model)
            ema = ExponentialMovingAverage(model, decay=0.99)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

            ckpt_1 = cfg.paths.checkpoints_dir / "epoch_0001.pt"
            ckpt_2 = cfg.paths.checkpoints_dir / "epoch_0002.pt"
            save_training_checkpoint(
                ckpt_1, model, ema, opt, epoch=1, global_step=10, best_val_loss=0.8,
                config_dict=cfg.to_dict(), history=[]
            )
            save_training_checkpoint(
                ckpt_2, model, ema, opt, epoch=2, global_step=20, best_val_loss=0.6,
                config_dict=cfg.to_dict(), history=[]
            )

            discovered = discover_checkpoints(cfg.paths.checkpoints_dir)
            self.assertEqual([p.name for p in discovered], ["epoch_0001.pt", "epoch_0002.pt"])

            report = evaluate_checkpoints(
                cfg=cfg,
                checkpoint_paths=discovered,
                device=torch.device("cpu"),
                num_samples=4,
                nrow=2,
                num_steps=10,
                seed=42,
            )

            self.assertEqual(len(report["checkpoints"]), 2)
            for row in report["checkpoints"]:
                self.assertGreater(row["total_params"], 0)
                self.assertGreater(row["checkpoint_size_mb"], 0.0)
                self.assertGreaterEqual(row["inference_time_sec"], 0.0)
                self.assertTrue(Path(row["grid_path"]).exists())

            prog_path = Path(report["progression_grid"])
            self.assertTrue(prog_path.exists())
            with Image.open(prog_path) as im:
                self.assertEqual(im.mode, "RGB")

            report_path = Path(report["report_path"])
            self.assertTrue(report_path.exists())
            parsed = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(len(parsed["checkpoints"]), 2)

    def test_educational_documentation_covers_all_required_topics(self) -> None:
        guide_path = PROJECT_ROOT / "docs" / "DEEP_LEARNING_AND_DDPM_GUIDE.md"
        self.assertTrue(guide_path.exists(), "Missing docs/DEEP_LEARNING_AND_DDPM_GUIDE.md")
        text = guide_path.read_text(encoding="utf-8").lower()
        required_keywords = [
            "image generation",
            "diffusion model",
            "gaussian noise",
            "forward diffusion",
            "predict noise",
            "u-net",
            "convolutional layers",
            "skip connections",
            "timestep embeddings",
            "loss function",
            "backpropagation",
            "reverse diffusion",
            "random noise become an image",
            "model checkpoint",
            "evaluate",
        ]
        for kw in required_keywords:
            self.assertIn(kw, text, msg=f"Documentation missing topic keyword: {kw}")


if __name__ == "__main__":
    unittest.main()
