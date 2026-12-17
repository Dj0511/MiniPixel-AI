"""Milestone 5: Inspect MiniUNet architecture, tensor shape trace, params, and VRAM.

Run from the project root:
    python scripts/inspect_unet.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import recommend_config  # noqa: E402
from minipixel.model import MiniUNet, count_parameters  # noqa: E402


def main() -> int:
    """Build MiniUNet from config, print shape trace, param count, and memory usage."""
    cfg = recommend_config()
    device = torch.device(cfg.resources.device)

    model = MiniUNet.from_config(cfg.model).to(device)
    total_params, trainable_params = count_parameters(model)
    param_mb = (total_params * 4) / (1024**2)

    batch_size = cfg.resources.batch_size
    x = torch.randn(batch_size, 3, 16, 16, device=device)
    t = torch.randint(0, cfg.diffusion.timesteps, (batch_size,), device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    out, trace = model.forward_with_trace(x, t, record_trace=True)
    loss = out.pow(2).mean()
    loss.backward()

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else None
    )

    # Verify batch size 1 as well
    model.eval()
    with torch.no_grad():
        x_one = torch.randn(1, 3, 16, 16, device=device)
        t_one = torch.tensor([500], dtype=torch.long, device=device)
        out_one = model(x_one, t_one)

    print("=== MiniPixel AI: MiniUNet Architecture Inspection ===")
    print(f"Device             : {device}")
    print(f"Base channels      : {cfg.model.base_channels}")
    print(f"Channel mults      : {cfg.model.channel_mults}")
    print(f"ResBlocks / stage  : {cfg.model.num_res_blocks}")
    print(f"Time embed dim     : {cfg.model.time_embed_dim}")
    print(f"Total parameters   : {total_params:,} ({total_params / 1e6:.3f} M)")
    print(f"Trainable params   : {trainable_params:,}")
    print(f"Weight size (fp32) : {param_mb:.2f} MiB")
    if peak_vram_mb is not None:
        print(f"Peak GPU VRAM      : {peak_vram_mb:.2f} MiB (fwd+bwd, batch={batch_size})")
    print(f"Batch=1 check      : {tuple(x_one.shape)} -> {tuple(out_one.shape)}")

    print("\n=== Stage-by-Stage Tensor Shapes ===")
    for stage, shape in trace:
        print(f"  {stage:<26s}: {shape}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
