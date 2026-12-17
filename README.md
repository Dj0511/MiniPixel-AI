# MiniPixel AI — 16×16 Image Generation Model From Scratch

> **Project Motto:** *Learn how generative AI actually works from the inside out—turning raw pixels into Gaussian noise and back into brand-new images with zero black boxes, zero pretrained weights, and pure PyTorch mathematics.*

MiniPixel AI is an educational deep learning project that builds an unconditional **Denoising Diffusion Probabilistic Model (DDPM)** with a lightweight **U-Net** in **PyTorch** from scratch to generate **16×16 RGB** images trained on resized **CIFAR-10**—designed and benchmarked to run cleanly on consumer laptops (**RTX 3050 4 GB VRAM / 8 GB RAM**) with automatic **CPU fallback**.

---

## Why This Project Exists

Instead of calling a high-level diffusion library, every mathematical and engineering layer is implemented and tested step by step:

- **Pixel → Tensor**: `32×32` `uint8` `[0, 255]` RGB images resized to `16×16` and normalized to `[-1, 1]` `float32` tensors.
- **Forward Diffusion**: Linear noise schedule ($\beta_t \in [10^{-4}, 0.02], T=1000$) and closed-form noising $x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon$.
- **Lightweight U-Net**: `4,341,571`-parameter encoder–bottleneck–decoder with sinusoidal timestep embeddings, `GroupNorm`, `SiLU`, and skip connections.
- **Training & EMA**: `AdamW` noise-prediction objective ($\text{MSE}(\epsilon, \hat{\epsilon}_\theta(x_t, t))$), Exponential Moving Average (`decay=0.999`) shadow weights, deterministic validation, and resumable checkpoints.
- **Reverse Diffusion & Export**: 1,000-step DDPM sampling from $x_{999} \sim \mathcal{N}(0, I)$ down to exact native `16×16` RGB PNGs.

Read the complete 15-topic walkthrough (with formulas, numerical examples, tensor shapes, and code links) in **[docs/DEEP_LEARNING_AND_DDPM_GUIDE.md](docs/DEEP_LEARNING_AND_DDPM_GUIDE.md)**.

---

## Milestone Status (Version 1 Complete)

| Milestone | Scope | Status | Measured Highlights & Key Files |
| :--- | :--- | :--- | :--- |
| **1. Environment & Hardware** | Inspect CPU/RAM/GPU, set hardware-aware presets | ✅ Complete | Detected RTX 3050 (4 GB VRAM), 7.35 GB RAM, `num_workers=0` ([config.py](src/minipixel/config.py), [inspect_env.py](scripts/inspect_env.py)) |
| **2. Dataset Download** | Download CIFAR-10, isolate train/val/test splits | ✅ Complete | `45,000` train / `5,000` val / `10,000` untouched test ([data.py](src/minipixel/data.py), [inspect_dataset.py](scripts/inspect_dataset.py)) |
| **3. Preprocessing & Tensors** | Resize `32×32 → 16×16`, normalize to `[-1, 1]` | ✅ Complete | `[B, 3, 16, 16]` `float32`, `32 vs 16` comparison grid ([inspect_tensors.py](scripts/inspect_tensors.py)) |
| **4. Forward Diffusion** | Beta/alpha/$\bar{\alpha}_t$ schedules & $q(x_t \mid x_0)$ | ✅ Complete | Verified variance schedule & strip at $t \in \{0..999\}$ ([diffusion.py](src/minipixel/diffusion.py), [visualize_forward_diffusion.py](scripts/visualize_forward_diffusion.py)) |
| **5. Small U-Net** | Encoder/decoder, skips, GroupNorm, SiLU, time MLP | ✅ Complete | `4,341,571` params, `256.44 MiB` peak VRAM at `batch=64` ([model.py](src/minipixel/model.py), [inspect_unet.py](scripts/inspect_unet.py)) |
| **6. Training Objective** | MSE noise loss, fixed-noise & stochastic overfit tests | ✅ Complete | Fixed eval `1.0576 → 0.0011`; stochastic probe `1.1463 → 0.0499` ([training.py](src/minipixel/training.py), [overfit_test.py](scripts/overfit_test.py)) |
| **7. Full Training Pipeline** | Benchmark, `config.yaml`, EMA, validation & resume | ✅ Complete | `batch=32, fp32` (`200.6 MiB` VRAM), 25 epochs: val loss `0.075155 → 0.045949` ([config.yaml](config.yaml), [train.py](scripts/train.py)) |
| **8. Reverse Diffusion** | Posterior mean/variance & step-by-step denoising | ✅ Complete | 1,000-step sampling `t=999 → 0` trajectory (`45.43 MiB` VRAM) ([inspect_reverse_diffusion.py](scripts/inspect_reverse_diffusion.py)) |
| **9. Image Generation** | Standalone CLI exporting exact `16×16` PNGs + grid | ✅ Complete | Generated 64 native `16×16` PNGs in `24.97 s` (`69.36 MiB` VRAM) ([generate.py](generate.py), [generation.py](src/minipixel/generation.py)) |
| **10. Evaluation & Docs** | Cross-checkpoint evaluation & 15-topic learning guide | ✅ Complete | Evaluated `epoch_0005`–`epoch_0025`, **43/43 tests passing** ([evaluate.py](scripts/evaluate.py), [evaluation.py](src/minipixel/evaluation.py)) |

---

## Project Structure

```text
MiniPixel-AI/
├── config.yaml                         # Hardware, dataset, model, diffusion & training settings
├── generate.py                         # CLI to generate 16×16 RGB PNGs & grids
├── requirements.txt                    # Python package dependencies
├── .gitignore                          # Excludes .venv/, data/, outputs/, checkpoints/
├── README.md                           # Project overview, statuses & commands
├── docs/
│   └── DEEP_LEARNING_AND_DDPM_GUIDE.md # 15-topic educational guide with formulas & shapes
├── scripts/
│   ├── inspect_env.py                  # Milestone 1: hardware & CUDA inspection
│   ├── inspect_dataset.py              # Milestone 2: CIFAR-10 download & raw inspection
│   ├── inspect_tensors.py              # Milestone 3: 16×16 tensor & DataLoader inspection
│   ├── visualize_forward_diffusion.py  # Milestone 4: forward noising visualization
│   ├── inspect_unet.py                 # Milestone 5: U-Net shape trace, params & VRAM
│   ├── overfit_test.py                 # Milestone 6: fixed-noise & stochastic overfit tests
│   ├── train.py                        # Milestone 7: full training, EMA, validation & resume
│   ├── inspect_reverse_diffusion.py    # Milestone 8: reverse denoising trajectory
│   └── evaluate.py                     # Milestone 10: cross-checkpoint evaluation & metrics
├── src/
│   └── minipixel/
│       ├── __init__.py
│       ├── config.py                   # Hardware detection & YAML configuration loader
│       ├── data.py                     # CIFAR-10 splits, 16×16 transforms, DataLoaders & grids
│       ├── diffusion.py                # NoiseSchedule, ForwardDiffusion & ReverseDiffusion
│       ├── evaluation.py               # Checkpoint evaluation, progression grids & JSON report
│       ├── generation.py               # Checkpoint loading & 16×16 PNG generation helpers
│       ├── model.py                    # MiniUNet with sinusoidal time embeddings & skip links
│       └── training.py                 # Loss, EMA, validation, benchmarking & checkpoints
└── tests/                              # 43 automated unit & integration tests
```

*(Runtime directories `data/`, `checkpoints/`, and `outputs/` are created automatically on execution and excluded from Git via `.gitignore`.)*

---

## Setup & Usage

### 1. Environment Setup (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

*(For CPU-only systems, omit `--index-url https://download.pytorch.org/whl/cu126`.)*

### 2. Inspect, Train, Generate & Evaluate

```powershell
# Inspect environment & download CIFAR-10
python scripts/inspect_env.py
python scripts/inspect_dataset.py
python scripts/inspect_tensors.py

# Run hardware benchmark & train (or resume toward 50 epochs)
python scripts/train.py --benchmark-only
python scripts/train.py
python scripts/train.py --resume

# Generate 64 exact 16x16 RGB PNGs from best EMA checkpoint
python generate.py --num-images 64 --seed 42

# Evaluate saved checkpoints & export progression grid
python scripts/evaluate.py

# Run all 43 automated tests
python -m unittest discover -s tests -v
```

---

## Roadmap for Future Enhancements (Version 2+)

Version 1 intentionally keeps the system focused on **unconditional 16×16 DDPM from scratch**. Planned next experiments once committed:

- **Faster Sampling**: Implement DDIM deterministic/strided sampling (`20–50` steps vs `1000`).
- **Cosine Noise Schedule**: Compare improved cosine schedule against linear $\beta_t$.
- **Higher Resolution & Conditioning**: Scale to `32×32` CIFAR-10, add self-attention at `8×8`, and explore class-conditional generation / classifier-free guidance.
- **Extended Training**: Continue training from Epoch 25 to 50+ epochs using `python scripts/train.py --resume`.
