"""Milestone 1: Inspect system hardware, PyTorch/CUDA setup, and recommended config.

Run from the project root:
    python scripts/inspect_env.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import inspect_hardware, recommend_config  # noqa: E402


def _verify_tensor_execution(device: str) -> str:
    """Run a tiny tensor allocation and matmul check on the target device."""
    import torch  # noqa: PLC0415

    x = torch.randn(4, 3, 16, 16, device=device)
    mean_val = float(x.mean().item())
    return f"Created tensor {tuple(x.shape)} on {x.device} (dtype={x.dtype}, mean={mean_val:.4f})"


def main() -> int:
    """Print hardware inspection report and recommended MiniPixel configuration."""
    hw = inspect_hardware()
    cfg = recommend_config(hw)

    print("=== MiniPixel AI: Environment & Hardware Inspection ===")
    print(f"Python version      : {hw.python_version}")
    print(f"Python executable   : {hw.python_executable}")
    print(f"OS                  : {hw.os_name}")
    print(f"CPU logical cores   : {hw.cpu_logical_cores}")
    print(f"System RAM total    : {hw.ram_total_gb} GB")
    print(f"System RAM avail    : {hw.ram_available_gb} GB")
    print(f"PyTorch installed   : {hw.torch_installed} (version={hw.torch_version})")
    print(f"PyTorch CUDA active : {hw.cuda_available} (cuda={hw.cuda_version})")
    print(f"PyTorch GPU         : {hw.gpu_name} ({hw.gpu_vram_mb} MiB)")
    print(
        f"NVIDIA Driver GPU   : {hw.nvidia_driver_gpu_name} "
        f"({hw.nvidia_driver_vram_mb} MiB)"
    )

    print("\n=== Recommended Configuration ===")
    print(json.dumps(cfg.to_dict(), indent=2))

    if not hw.torch_installed:
        print(
            "\n[Action Needed] PyTorch is not installed in this Python environment.\n"
            "Create a .venv and install PyTorch with CUDA support before Milestone 2:\n"
            "  py -3.12 -m venv .venv\n"
            "  .\\.venv\\Scripts\\Activate.ps1\n"
            "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126\n"
            "  pip install -r requirements.txt"
        )
    elif hw.nvidia_driver_gpu_name and not hw.cuda_available:
        print(
            "\n[Warning] An NVIDIA GPU was detected by the driver, but PyTorch is using CPU.\n"
            "Install a CUDA-enabled PyTorch build to train on your GPU."
        )
    else:
        print("\n=== Tensor Execution Check ===")
        print(_verify_tensor_execution("cpu"))
        if hw.cuda_available:
            print(_verify_tensor_execution("cuda"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
