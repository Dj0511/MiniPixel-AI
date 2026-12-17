"""Milestone 7 tests: config.yaml, EMA, validation, recoverable checkpoints, and logs."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import DiffusionConfig, ProjectConfig, load_config_yaml  # noqa: E402
from minipixel.diffusion import ForwardDiffusion  # noqa: E402
from minipixel.model import MiniUNet  # noqa: E402
from minipixel.training import (  # noqa: E402
    ExponentialMovingAverage,
    benchmark_batch_sizes,
    evaluate_validation,
    load_training_checkpoint,
    save_training_checkpoint,
    train_one_epoch,
)
from scripts.train import write_training_artifacts  # noqa: E402


def _tiny_unet() -> MiniUNet:
    return MiniUNet(
        in_channels=3,
        out_channels=3,
        base_channels=16,
        channel_mults=(1, 2),
        num_res_blocks=1,
        time_embed_dim=32,
        dropout=0.0,
    )


class TestTrainingPipeline(unittest.TestCase):
    """Verify full Milestone 7 pipeline components without running 50-epoch training."""

    def test_load_config_yaml_reads_project_config(self) -> None:
        cfg_path = PROJECT_ROOT / "config.yaml"
        self.assertTrue(cfg_path.exists())
        cfg = load_config_yaml(cfg_path)
        self.assertEqual(cfg.training.epochs, 50)
        self.assertAlmostEqual(cfg.training.learning_rate, 2e-4, places=7)
        self.assertAlmostEqual(cfg.training.ema_decay, 0.999, places=6)
        self.assertEqual(cfg.resources.num_workers, 0)
        self.assertEqual(cfg.model.channel_mults, (1, 2, 2))

    def test_ema_update_and_state_roundtrip(self) -> None:
        torch.manual_seed(0)
        model = _tiny_unet()
        ema = ExponentialMovingAverage(model, decay=0.9)

        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)
        ema.update(model)

        # EMA shadow should move 10% toward live weights, not equal them
        for ema_p, live_p in zip(ema.ema_model.parameters(), model.parameters()):
            self.assertFalse(torch.allclose(ema_p, live_p))

        state = ema.state_dict()
        restored = ExponentialMovingAverage(_tiny_unet(), decay=0.5)
        restored.load_state_dict(state)
        self.assertAlmostEqual(restored.decay, 0.9, places=6)
        for p1, p2 in zip(ema.ema_model.parameters(), restored.ema_model.parameters()):
            self.assertTrue(torch.allclose(p1, p2))

    def test_train_epoch_validation_and_reproducible_resume(self) -> None:
        torch.manual_seed(42)
        x_train = torch.randn(16, 3, 16, 16).clamp(-1.0, 1.0)
        y_train = torch.zeros(16, dtype=torch.long)
        x_val = torch.randn(8, 3, 16, 16).clamp(-1.0, 1.0)
        y_val = torch.zeros(8, dtype=torch.long)

        train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=8, shuffle=False)
        val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=4, shuffle=False)
        device = torch.device("cpu")
        forward = ForwardDiffusion.from_config(DiffusionConfig(timesteps=100)).to(device)

        model = _tiny_unet()
        ema = ExponentialMovingAverage(model, decay=0.99)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        loss_1, step_1, _, _, tput_1 = train_one_epoch(
            model=model,
            ema=ema,
            optimizer=optimizer,
            forward_diffusion=forward,
            train_loader=train_loader,
            device=device,
            epoch=1,
            global_step=0,
            log_interval=0,
        )
        self.assertTrue(torch.isfinite(torch.tensor(loss_1)))
        self.assertEqual(step_1, 2)
        self.assertGreater(tput_1, 0.0)

        # Deterministic validation: calling twice on same EMA weights gives identical value
        val_a = evaluate_validation(ema.ema_model, forward, val_loader, device, seed=42)
        val_b = evaluate_validation(ema.ema_model, forward, val_loader, device, seed=42)
        self.assertAlmostEqual(val_a, val_b, places=6)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "latest.pt"
            save_training_checkpoint(
                ckpt_path,
                model=model,
                ema=ema,
                optimizer=optimizer,
                epoch=1,
                global_step=step_1,
                best_val_loss=val_a,
                config_dict={},
                history=[{"epoch": 1, "val_loss": val_a}],
            )

            # Train uninterrupted epoch 2
            loss_2_uninterrupted, step_2_unint, _, _, _ = train_one_epoch(
                model=model,
                ema=ema,
                optimizer=optimizer,
                forward_diffusion=forward,
                train_loader=train_loader,
                device=device,
                epoch=2,
                global_step=step_1,
                log_interval=0,
            )

            # Restore checkpoint into fresh objects and run epoch 2 -> exact match!
            resumed_model = _tiny_unet()
            resumed_ema = ExponentialMovingAverage(resumed_model, decay=0.99)
            resumed_opt = torch.optim.AdamW(resumed_model.parameters(), lr=1e-3)
            meta = load_training_checkpoint(
                ckpt_path,
                model=resumed_model,
                ema=resumed_ema,
                optimizer=resumed_opt,
                map_location=device,
                restore_rng=True,
            )
            self.assertEqual(meta["epoch"], 1)
            self.assertEqual(meta["global_step"], 2)

            loss_2_resumed, step_2_res, _, _, _ = train_one_epoch(
                model=resumed_model,
                ema=resumed_ema,
                optimizer=resumed_opt,
                forward_diffusion=forward,
                train_loader=train_loader,
                device=device,
                epoch=2,
                global_step=meta["global_step"],
                log_interval=0,
            )
            self.assertEqual(step_2_unint, step_2_res)
            self.assertAlmostEqual(loss_2_uninterrupted, loss_2_resumed, places=6)

    def test_benchmark_helper_and_log_artifacts_export(self) -> None:
        device = torch.device("cpu")
        forward = ForwardDiffusion.from_config(DiffusionConfig(timesteps=100)).to(device)
        results = benchmark_batch_sizes(
            model_factory=_tiny_unet,
            forward_diffusion=forward,
            device=device,
            batch_sizes=(4, 8),
            warmup_steps=1,
            measure_steps=2,
            test_amp=False,
        )
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r.stable for r in results))
        self.assertTrue(all(r.throughput_img_per_sec > 0 for r in results))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = ProjectConfig()
            cfg.paths.logs_dir = tmp / "logs"
            cfg.paths.checkpoints_dir = tmp / "checkpoints"
            cfg.paths.ensure_dirs()

            history = [
                {
                    "epoch": 1,
                    "global_step": 10,
                    "train_loss": 0.9,
                    "val_loss": 0.85,
                    "lr": 2e-4,
                    "epoch_duration_sec": 1.2,
                    "gpu_mem_allocated_mb": 50.0,
                    "peak_vram_mb": 80.0,
                    "throughput_img_per_sec": 100.0,
                },
                {
                    "epoch": 2,
                    "global_step": 20,
                    "train_loss": 0.6,
                    "val_loss": 0.58,
                    "lr": 2e-4,
                    "epoch_duration_sec": 1.1,
                    "gpu_mem_allocated_mb": 50.0,
                    "peak_vram_mb": 80.0,
                    "throughput_img_per_sec": 105.0,
                },
            ]
            artifacts = write_training_artifacts(
                cfg=cfg,
                history=history,
                best_val_loss=0.58,
                best_epoch=2,
                total_training_sec=2.3,
                total_params=10000,
                interrupted=False,
            )
            for key in ("csv", "summary", "train_loss_curve", "val_loss_curve", "combined_loss_curve"):
                path = Path(artifacts[key])
                self.assertTrue(path.exists(), msg=f"Missing artifact {key}")
                self.assertGreater(path.stat().st_size, 0)
            with Image.open(artifacts["combined_loss_curve"]) as im:
                self.assertEqual(im.mode, "RGB")

    def test_cuda_checkpoint_resume_with_rng_states(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        device = torch.device("cuda")
        model = _tiny_unet().to(device)
        ema = ExponentialMovingAverage(model, decay=0.99)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "cuda_latest.pt"
            save_training_checkpoint(
                ckpt,
                model=model,
                ema=ema,
                optimizer=optimizer,
                epoch=1,
                global_step=10,
                best_val_loss=0.5,
                config_dict={},
                history=[],
            )
            resumed_model = _tiny_unet().to(device)
            resumed_ema = ExponentialMovingAverage(resumed_model, decay=0.99)
            resumed_opt = torch.optim.AdamW(resumed_model.parameters(), lr=1e-3)
            meta = load_training_checkpoint(
                ckpt,
                model=resumed_model,
                ema=resumed_ema,
                optimizer=resumed_opt,
                map_location=device,
                restore_rng=True,
            )
            self.assertEqual(meta["epoch"], 1)
            self.assertEqual(meta["global_step"], 10)


if __name__ == "__main__":
    unittest.main()
