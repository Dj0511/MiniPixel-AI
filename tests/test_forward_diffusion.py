"""Milestone 4 tests: DDPM noise schedule validity and forward diffusion math."""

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

from minipixel.config import DiffusionConfig  # noqa: E402
from minipixel.diffusion import (  # noqa: E402
    ForwardDiffusion,
    NoiseSchedule,
    build_beta_schedule,
    extract_by_timestep,
)


class TestForwardDiffusion(unittest.TestCase):
    """Verify noise schedule properties, tensor shapes, and q_sample numerical behavior."""

    def test_linear_schedule_validity(self) -> None:
        cfg = DiffusionConfig(timesteps=1000, beta_schedule="linear", beta_start=1e-4, beta_end=0.02)
        schedule = NoiseSchedule.from_config(cfg)

        self.assertEqual(tuple(schedule.betas.shape), (1000,))
        self.assertEqual(schedule.betas.dtype, torch.float32)
        self.assertTrue(torch.all(torch.isfinite(schedule.betas)))
        self.assertTrue(torch.all(torch.isfinite(schedule.alphas_cumprod)))

        self.assertAlmostEqual(float(schedule.betas[0]), 1e-4, places=6)
        self.assertAlmostEqual(float(schedule.betas[-1]), 0.02, places=6)
        self.assertTrue(torch.all((schedule.betas > 0.0) & (schedule.betas < 1.0)))

        # alphas = 1 - betas, and cumulative product strictly decreases
        self.assertTrue(torch.allclose(schedule.alphas, 1.0 - schedule.betas, atol=1e-6))
        diffs = schedule.alphas_cumprod[1:] - schedule.alphas_cumprod[:-1]
        self.assertTrue(torch.all(diffs < 0.0))
        self.assertGreater(float(schedule.alphas_cumprod[0]), 0.999)
        self.assertLess(float(schedule.alphas_cumprod[-1]), 1e-4)

        # Signal power + noise power = 1 at every timestep
        power_sum = schedule.sqrt_alphas_cumprod**2 + schedule.sqrt_one_minus_alphas_cumprod**2
        self.assertTrue(torch.allclose(power_sum, torch.ones_like(power_sum), atol=1e-6))

    def test_invalid_schedule_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            build_beta_schedule(timesteps=1)
        with self.assertRaises(ValueError):
            build_beta_schedule(timesteps=100, beta_start=0.02, beta_end=0.01)
        with self.assertRaises(ValueError):
            build_beta_schedule(timesteps=100, beta_schedule="unknown")

    def test_q_sample_shapes_arbitrary_timesteps_and_exact_formula(self) -> None:
        cfg = DiffusionConfig(timesteps=1000)
        forward = ForwardDiffusion.from_config(cfg)

        x_0 = torch.linspace(-1.0, 1.0, steps=8 * 3 * 16 * 16).reshape(8, 3, 16, 16)
        t = torch.tensor([0, 17, 50, 100, 250, 500, 750, 999], dtype=torch.long)
        torch.manual_seed(123)
        eps = torch.randn_like(x_0)

        x_t, returned_eps = forward.q_sample(x_0, t, noise=eps)
        self.assertEqual(tuple(x_t.shape), (8, 3, 16, 16))
        self.assertEqual(tuple(returned_eps.shape), (8, 3, 16, 16))
        self.assertTrue(torch.equal(eps, returned_eps))
        self.assertTrue(torch.all(torch.isfinite(x_t)))

        # Verify exact match with closed-form DDPM formula
        s_ab = extract_by_timestep(forward.schedule.sqrt_alphas_cumprod, t, x_0.shape)
        s_omab = extract_by_timestep(forward.schedule.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        expected = s_ab * x_0 + s_omab * eps
        self.assertTrue(torch.allclose(x_t, expected, atol=1e-6))

    def test_terminal_timestep_approaches_standard_gaussian(self) -> None:
        cfg = DiffusionConfig(timesteps=1000)
        forward = ForwardDiffusion.from_config(cfg)

        torch.manual_seed(7)
        x_0 = torch.ones(256, 3, 16, 16)  # constant non-zero signal
        t_end = torch.full((256,), 999, dtype=torch.long)
        x_end, _ = forward.q_sample(x_0, t_end)

        # At t=999, original signal is almost completely erased; distribution ~ N(0, 1)
        self.assertLess(abs(float(x_end.mean())), 0.05)
        self.assertAlmostEqual(float(x_end.std()), 1.0, delta=0.05)

    def test_out_of_range_timestep_raises(self) -> None:
        forward = ForwardDiffusion.from_config(DiffusionConfig(timesteps=1000))
        x_0 = torch.zeros(2, 3, 16, 16)
        with self.assertRaises(ValueError):
            forward.q_sample(x_0, torch.tensor([-1, 5], dtype=torch.long))
        with self.assertRaises(ValueError):
            forward.q_sample(x_0, torch.tensor([0, 1000], dtype=torch.long))

    def test_cuda_execution_when_available(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        forward = ForwardDiffusion.from_config(DiffusionConfig()).to("cuda")
        x_0 = torch.zeros(4, 3, 16, 16, device="cuda")
        t = torch.tensor([0, 250, 500, 999], dtype=torch.long, device="cuda")
        x_t, noise = forward.q_sample(x_0, t)
        self.assertEqual(x_t.device.type, "cuda")
        self.assertEqual(noise.device.type, "cuda")
        self.assertEqual(tuple(x_t.shape), (4, 3, 16, 16))

    def test_forward_strip_visualization_export(self) -> None:
        from scripts.visualize_forward_diffusion import (  # noqa: PLC0415
            DEFAULT_TIMESTEPS,
            save_forward_diffusion_strip,
        )

        forward = ForwardDiffusion.from_config(DiffusionConfig())
        x_0 = torch.zeros(1, 3, 16, 16)
        t = torch.tensor(DEFAULT_TIMESTEPS, dtype=torch.long)
        x_t, _ = forward.q_sample(x_0.repeat(len(DEFAULT_TIMESTEPS), 1, 1, 1), t)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = save_forward_diffusion_strip(
                clean_image=x_0.squeeze(0),
                noisy_images=x_t,
                timesteps=DEFAULT_TIMESTEPS,
                output_path=Path(tmpdir) / "strip.png",
                class_label="test",
            )
            self.assertTrue(out.exists())
            with Image.open(out) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertGreater(im.size[0], 500)


if __name__ == "__main__":
    unittest.main()
