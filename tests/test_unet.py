"""Milestone 5 tests: MiniUNet shapes, timestep conditioning, devices, and gradients."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import ModelConfig, recommend_config  # noqa: E402
from minipixel.model import MiniUNet, count_parameters  # noqa: E402


class TestMiniUNet(unittest.TestCase):
    """Verify U-Net forward/backward passes, shape preservation, and conditioning."""

    def test_output_shape_across_batch_sizes_including_one(self) -> None:
        cfg = ModelConfig(base_channels=48, channel_mults=(1, 2, 2), num_res_blocks=2, dropout=0.0)
        model = MiniUNet.from_config(cfg)
        model.eval()

        for batch_size in (1, 4, 16, 64):
            x = torch.randn(batch_size, 3, 16, 16)
            t = torch.randint(0, 1000, (batch_size,))
            with torch.no_grad():
                out = model(x, t)
            self.assertEqual(tuple(out.shape), (batch_size, 3, 16, 16))
            self.assertEqual(out.dtype, torch.float32)
            self.assertTrue(torch.all(torch.isfinite(out)))

    def test_timestep_conditioning_changes_output(self) -> None:
        torch.manual_seed(0)
        model = MiniUNet(base_channels=32, channel_mults=(1, 2, 2), dropout=0.0)
        model.eval()

        x = torch.randn(2, 3, 16, 16)
        t_early = torch.tensor([0, 10], dtype=torch.long)
        t_late = torch.tensor([900, 999], dtype=torch.long)

        with torch.no_grad():
            out_early = model(x, t_early)
            out_late = model(x, t_late)

        self.assertFalse(torch.allclose(out_early, out_late))

    def test_gradient_propagation_and_no_nans(self) -> None:
        torch.manual_seed(42)
        model = MiniUNet(base_channels=32, channel_mults=(1, 2, 2), dropout=0.1)
        model.train()

        x = torch.randn(4, 3, 16, 16)
        t = torch.tensor([0, 250, 500, 999], dtype=torch.long)
        target = torch.randn_like(x)

        pred = model(x, t)
        loss = torch.nn.functional.mse_loss(pred, target)
        self.assertTrue(torch.isfinite(loss))

        loss.backward()
        grad_norms = []
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"Missing gradient for {name}")
            self.assertTrue(torch.all(torch.isfinite(param.grad)), msg=f"Non-finite grad: {name}")
            grad_norms.append(float(param.grad.abs().sum()))

        self.assertGreater(sum(grad_norms), 0.0)

    def test_parameter_count_and_configurable_widths(self) -> None:
        compact = MiniUNet.from_config(ModelConfig(base_channels=48))
        standard = MiniUNet.from_config(ModelConfig(base_channels=64))

        compact_total, compact_train = count_parameters(compact)
        standard_total, _ = count_parameters(standard)

        self.assertEqual(compact_total, compact_train)
        self.assertGreater(compact_total, 500_000)
        self.assertLess(compact_total, 5_000_000)
        self.assertGreater(standard_total, compact_total)

        # Recommended config for current hardware should instantiate cleanly
        rec_model = MiniUNet.from_config(recommend_config().model)
        rec_total, _ = count_parameters(rec_model)
        self.assertGreater(rec_total, 500_000)

    def test_invalid_inputs_raise_value_error(self) -> None:
        model = MiniUNet(base_channels=32, channel_mults=(1, 2, 2))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 1, 16, 16), torch.tensor([0, 1]))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 3, 15, 15), torch.tensor([0, 1]))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 3, 16, 16), torch.tensor([0]))

    def test_cuda_forward_and_backward_when_available(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        cfg = recommend_config()
        model = MiniUNet.from_config(cfg.model).to("cuda")
        x = torch.randn(4, 3, 16, 16, device="cuda")
        t = torch.tensor([0, 100, 500, 999], dtype=torch.long, device="cuda")
        pred = model(x, t)
        self.assertEqual(pred.device.type, "cuda")
        self.assertEqual(tuple(pred.shape), (4, 3, 16, 16))
        self.assertTrue(torch.all(torch.isfinite(pred)))
        pred.pow(2).mean().backward()


if __name__ == "__main__":
    unittest.main()
