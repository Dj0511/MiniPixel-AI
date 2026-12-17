"""Milestone 6 tests: DDPM training step, overfit convergence, and checkpoints."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import DiffusionConfig  # noqa: E402
from minipixel.diffusion import ForwardDiffusion  # noqa: E402
from minipixel.model import MiniUNet  # noqa: E402
from minipixel.training import (  # noqa: E402
    compute_ddpm_loss,
    ddpm_train_step,
    load_checkpoint,
    save_checkpoint,
)


def _tiny_unet() -> MiniUNet:
    """Create a compact MiniUNet for fast deterministic unit tests."""
    return MiniUNet(
        in_channels=3,
        out_channels=3,
        base_channels=16,
        channel_mults=(1, 2),
        num_res_blocks=1,
        time_embed_dim=32,
        dropout=0.0,
    )


class TestTrainingObjective(unittest.TestCase):
    """Verify training step execution, weight updates, overfit, and checkpointing."""

    def test_single_train_step_updates_weights_and_returns_finite_metrics(self) -> None:
        torch.manual_seed(42)
        model = _tiny_unet()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        forward = ForwardDiffusion.from_config(DiffusionConfig(timesteps=100))

        before_params = copy.deepcopy([p.detach().clone() for p in model.parameters()])
        x_0 = torch.randn(4, 3, 16, 16)

        metrics = ddpm_train_step(
            model=model,
            optimizer=optimizer,
            forward_diffusion=forward,
            x_0=x_0,
            iteration=1,
        )

        self.assertEqual(metrics.iteration, 1)
        self.assertTrue(torch.isfinite(torch.tensor(metrics.loss)))
        self.assertGreater(metrics.grad_norm, 0.0)
        self.assertAlmostEqual(metrics.lr, 1e-3, places=7)
        self.assertGreaterEqual(metrics.iter_time_ms, 0.0)

        any_changed = any(
            not torch.equal(prev, curr.detach())
            for prev, curr in zip(before_params, model.parameters())
        )
        self.assertTrue(any_changed, "Model parameters did not update after optimizer.step()")

    def test_fixed_noise_overfit_reduces_loss_substantially(self) -> None:
        torch.manual_seed(7)
        model = _tiny_unet()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
        forward = ForwardDiffusion.from_config(DiffusionConfig(timesteps=100))

        x_0 = torch.randn(4, 3, 16, 16).clamp(-1.0, 1.0)
        t_fixed = torch.tensor([5, 25, 50, 80], dtype=torch.long)
        noise_fixed = torch.randn_like(x_0)

        losses: list[float] = []
        for step in range(1, 61):
            m = ddpm_train_step(
                model=model,
                optimizer=optimizer,
                forward_diffusion=forward,
                x_0=x_0,
                iteration=step,
                t=t_fixed,
                noise=noise_fixed,
            )
            losses.append(m.loss)

        self.assertLess(losses[-1], losses[0] * 0.25)

    def test_stochastic_one_batch_training_runs_cleanly(self) -> None:
        torch.manual_seed(11)
        model = _tiny_unet()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        forward = ForwardDiffusion.from_config(DiffusionConfig(timesteps=100))
        x_0 = torch.randn(4, 3, 16, 16).clamp(-1.0, 1.0)

        losses = []
        for step in range(1, 16):
            m = ddpm_train_step(
                model=model,
                optimizer=optimizer,
                forward_diffusion=forward,
                x_0=x_0,
                iteration=step,
            )
            self.assertTrue(torch.isfinite(torch.tensor(m.loss)))
            losses.append(m.loss)
        self.assertEqual(len(losses), 15)

    def test_checkpoint_save_and_load_restores_exact_state(self) -> None:
        torch.manual_seed(99)
        model = _tiny_unet()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
        forward = ForwardDiffusion.from_config(DiffusionConfig(timesteps=100))
        x_0 = torch.randn(4, 3, 16, 16)

        ddpm_train_step(model, optimizer, forward, x_0, iteration=1)

        model.eval()
        t_eval = torch.tensor([0, 10, 50, 99], dtype=torch.long)
        with torch.no_grad():
            expected_out = model(x_0, t_eval)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test_ckpt.pt"
            save_checkpoint(
                ckpt_path,
                model=model,
                optimizer=optimizer,
                metadata={"step": 1, "loss": 0.42},
            )

            restored_model = _tiny_unet()
            restored_opt = torch.optim.AdamW(restored_model.parameters(), lr=5e-4)
            meta = load_checkpoint(ckpt_path, restored_model, restored_opt, map_location="cpu")

            self.assertEqual(meta["step"], 1)
            self.assertAlmostEqual(meta["loss"], 0.42, places=6)

            restored_model.eval()
            with torch.no_grad():
                actual_out = restored_model(x_0, t_eval)

            self.assertTrue(torch.allclose(expected_out, actual_out, atol=1e-6))

    def test_cuda_training_step_when_available(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        torch.manual_seed(5)
        model = _tiny_unet().to("cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        forward = ForwardDiffusion.from_config(DiffusionConfig(timesteps=100)).to("cuda")
        x_0 = torch.randn(4, 3, 16, 16, device="cuda")

        metrics = ddpm_train_step(model, optimizer, forward, x_0, iteration=1)
        self.assertIsNotNone(metrics.gpu_mem_peak_mb)
        self.assertGreater(metrics.gpu_mem_peak_mb or 0.0, 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(metrics.loss)))

        with torch.no_grad():
            loss, pred, noise = compute_ddpm_loss(model, forward, x_0)
            self.assertEqual(tuple(pred.shape), (4, 3, 16, 16))
            self.assertEqual(tuple(noise.shape), (4, 3, 16, 16))
            self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
