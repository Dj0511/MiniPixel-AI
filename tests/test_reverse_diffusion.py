"""Milestone 8 tests: DDPM reverse diffusion sampling equations and shapes."""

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
from minipixel.diffusion import ReverseDiffusion, build_sampling_timesteps  # noqa: E402
from minipixel.model import MiniUNet  # noqa: E402
from scripts.inspect_reverse_diffusion import save_reverse_trajectory_strip  # noqa: E402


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


class TestReverseDiffusion(unittest.TestCase):
    """Verify reverse diffusion schedule, posterior math, shapes, and determinism."""

    def test_build_sampling_timesteps(self) -> None:
        full = build_sampling_timesteps(1000, num_steps=None)
        self.assertEqual(len(full), 1000)
        self.assertEqual(full[0], 999)
        self.assertEqual(full[-1], 0)

        sub = build_sampling_timesteps(1000, num_steps=50)
        self.assertEqual(len(sub), 50)
        self.assertEqual(sub[0], 999)
        self.assertEqual(sub[-1], 0)
        self.assertTrue(all(sub[i] > sub[i + 1] for i in range(len(sub) - 1)))

        with self.assertRaises(ValueError):
            build_sampling_timesteps(1000, num_steps=0)
        with self.assertRaises(ValueError):
            build_sampling_timesteps(1000, num_steps=1001)

    def test_p_sample_step_matches_textbook_ddpm_mean_when_unclipped(self) -> None:
        torch.manual_seed(0)
        model = _tiny_unet().eval()
        sampler = ReverseDiffusion.from_config(DiffusionConfig(timesteps=100))

        x_t = torch.randn(2, 3, 16, 16)
        t_val = 42
        t_batch = torch.full((2,), t_val, dtype=torch.long)

        with torch.no_grad():
            pred_eps = model(x_t, t_batch)
            beta_t = sampler.schedule.betas[t_val]
            alpha_t = sampler.schedule.alphas[t_val]
            alpha_bar_t = sampler.schedule.alphas_cumprod[t_val]
            alpha_bar_prev = sampler.schedule.alphas_cumprod[t_val - 1]

            direct_mean = (1.0 / torch.sqrt(alpha_t)) * (
                x_t - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * pred_eps
            )
            posterior_var = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)

            gen = torch.Generator().manual_seed(123)
            z = torch.randn(x_t.shape, generator=gen)
            expected = direct_mean + torch.sqrt(posterior_var) * z

            actual = sampler.p_sample_step(
                model=model,
                x_t=x_t,
                t_curr=t_val,
                t_prev=t_val - 1,
                clip_denoised=False,
                generator=torch.Generator().manual_seed(123),
            )

        self.assertTrue(torch.allclose(actual, expected, atol=1e-5))

    def test_sample_outputs_shapes_bounds_and_seed_reproducibility(self) -> None:
        torch.manual_seed(1)
        model = _tiny_unet().eval()
        sampler = ReverseDiffusion.from_config(DiffusionConfig(timesteps=100))

        out_a, snaps = sampler.sample(
            model=model,
            shape=(2, 3, 16, 16),
            device="cpu",
            num_steps=20,
            seed=99,
            capture_steps={99, 0},
        )
        out_b, _ = sampler.sample(
            model=model,
            shape=(2, 3, 16, 16),
            device="cpu",
            num_steps=20,
            seed=99,
        )
        out_c, _ = sampler.sample(
            model=model,
            shape=(2, 3, 16, 16),
            device="cpu",
            num_steps=20,
            seed=100,
        )

        self.assertEqual(tuple(out_a.shape), (2, 3, 16, 16))
        self.assertEqual(out_a.dtype, torch.float32)
        self.assertTrue(torch.all(torch.isfinite(out_a)))
        self.assertGreaterEqual(float(out_a.min()), -1.0)
        self.assertLessEqual(float(out_a.max()), 1.0)
        self.assertTrue(torch.allclose(out_a, out_b, atol=1e-6))
        self.assertFalse(torch.allclose(out_a, out_c))
        self.assertIn(99, snaps)
        self.assertIn(0, snaps)

    def test_trajectory_strip_export_and_cuda_sampling(self) -> None:
        model = _tiny_unet()
        sampler = ReverseDiffusion.from_config(DiffusionConfig(timesteps=50))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)

        out, snaps = sampler.sample(
            model=model,
            shape=(2, 3, 16, 16),
            device=device,
            num_steps=10,
            seed=7,
            capture_steps={49, 0},
        )
        self.assertEqual(out.device.type, device)
        self.assertEqual(tuple(out.shape), (2, 3, 16, 16))

        with tempfile.TemporaryDirectory() as tmpdir:
            png_path = save_reverse_trajectory_strip(
                snapshots=snaps,
                steps=(49, 0),
                output_path=Path(tmpdir) / "rev.png",
                num_rows=2,
            )
            self.assertTrue(png_path.exists())
            with Image.open(png_path) as im:
                self.assertEqual(im.mode, "RGB")


if __name__ == "__main__":
    unittest.main()
