# MiniPixel AI: Complete Deep Learning & DDPM Architecture Guide

This guide explains every core concept behind **MiniPixel AI**—from raw RGB pixels to training a 4.34M-parameter U-Net DDPM from scratch and sampling brand-new **16×16 RGB** images out of pure Gaussian noise.

---

## System Architecture Overview

```mermaid
flowchart LR
    A["CIFAR-10 32x32 uint8\n[0, 255]"] --> B["Resize + Normalize\n[B, 3, 16, 16] in [-1, 1]"]
    B --> C["ForwardDiffusion.q_sample\nx_t = sqrt(ab_t)*x_0 + sqrt(1-ab_t)*eps"]
    C --> D["MiniUNet(x_t, t)\n4.34M params"]
    D --> E["MSE Loss\n||eps - pred_eps||^2"]
    E --> F["AdamW + EMA (0.999)\noutputs/checkpoints/best.pt"]
    F --> G["ReverseDiffusion.sample\nt = 999 -> 0"]
    G --> H["16x16 RGB PNGs\noutputs/samples/generated/"]
```

---

## 1. What Is Image Generation?

**Image generation** is the task of learning the probability distribution $p(x)$ of real images in a dataset so a model can synthesize **brand-new images** that look like they came from the same world—without copying existing training examples.

- In MiniPixel AI, an image is a point in a `3 × 16 × 16 = 768`-dimensional continuous space (`[-1, 1]^768`).
- Most random points in that 768-dimensional space look like colorful TV static. Only a tiny, structured subset corresponds to plausible objects (cars, animals, ships, skies).
- **Code reference**: `src/minipixel/data.py` (`build_image_transform`, `create_dataloaders`).

---

## 2. What Is a Diffusion Model?

A **Denoising Diffusion Probabilistic Model (DDPM)** learns to generate images by reversing a gradual destruction process:

1. **Forward process (easy, fixed math)**: Slowly corrupt a clean image $x_0$ with Gaussian noise over $T = 1000$ steps until $x_{999}$ is pure random noise.
2. **Reverse process (learned neural network)**: Train a neural network to predict and peel off a tiny slice of noise one step at a time, turning pure noise $x_{999} \sim \mathcal{N}(0, I)$ back into a clean image $\hat{x}_0$.

Instead of trying to hallucinate a complete 768-pixel scene in a single leap, the model solves 1,000 small, manageable denoising steps.

- **Code reference**: `src/minipixel/diffusion.py` (`NoiseSchedule`, `ForwardDiffusion`, `ReverseDiffusion`).

---

## 3. What Is Gaussian Noise?

**Standard Gaussian noise** $\epsilon \sim \mathcal{N}(0, I)$ draws each pixel channel independently from a bell-curve distribution with **mean `0.0`** and **standard deviation `1.0`**.

- Roughly 68% of sampled values fall in `[-1.0, +1.0]`, and ~95% fall in `[-2.0, +2.0]`.
- **Why Gaussian?**
  1. Adding two independent Gaussians always yields another Gaussian whose variances add: $a\,\mathcal{N}(0, I) + b\,\mathcal{N}(0, I) = \sqrt{a^2 + b^2}\,\mathcal{N}(0, I)$.
  2. Our normalized CIFAR-10 tensors are centered near `0` in `[-1, 1]`, so zero-mean unit-variance Gaussian noise blends smoothly with image pixels.
- **Numerical example**: For a single pixel channel $x_0 = 0.40$ and sampled noise $\epsilon = -0.80$, with signal weight $0.8$ and noise weight $0.6$, the noisy pixel is $0.8(0.40) + 0.6(-0.80) = -0.16$.
- **Code reference**: `src/minipixel/diffusion.py` (`torch.randn_like(x_0)` inside `ForwardDiffusion.q_sample`).

---

## 4. How Does Forward Diffusion Work?

Forward diffusion uses a **linear beta schedule** $\beta_t \in [10^{-4}, 0.02]$ across $t \in \{0, \dots, 999\}$:

$$\alpha_t = 1 - \beta_t, \qquad \bar{\alpha}_t = \prod_{s=0}^{t} \alpha_s$$

Because Gaussians add cleanly, we can jump from clean image $x_0$ directly to **any** timestep $t$ in a single closed-form equation:

$$x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)$$

- **Tensor shapes**:
  - `x_0`: `[B, 3, 16, 16]`
  - `t`: `[B]` (random integers in `[0, 999]`)
  - `sqrt(alpha_bar_t)` reshaped to `[B, 1, 1, 1]` for broadcasting
  - `x_t`, `epsilon`: `[B, 3, 16, 16]`
- **Numerical examples (measured from our linear schedule)**:
  - At $t = 0$: $\bar{\alpha}_0 = 0.99990 \implies x_0\text{ weight } 0.99995,\; \epsilon\text{ weight } 0.01000$ (nearly clean).
  - At $t = 250$: $\bar{\alpha}_{250} = 0.52142 \implies x_0\text{ weight } 0.72210,\; \epsilon\text{ weight } 0.69179$ (half signal, half noise).
  - At $t = 999$: $\bar{\alpha}_{999} = 0.00004 \implies x_0\text{ weight } 0.00635,\; \epsilon\text{ weight } 0.99998$ (pure $\mathcal{N}(0, I)$ noise).
- **Code reference**: `src/minipixel/diffusion.py` (`build_beta_schedule`, `NoiseSchedule`, `extract_by_timestep`, `ForwardDiffusion.q_sample`), `scripts/visualize_forward_diffusion.py`.

---

## 5. Why Does a Neural Network Learn to Predict Noise?

In `compute_ddpm_loss()`, the U-Net takes $(x_t, t)$ and predicts $\hat{\epsilon} = \epsilon_\theta(x_t, t)$ rather than directly predicting the clean image $\hat{x}_0$.

Why?
1. **Stationary target scale**: The true noise $\epsilon$ always has mean `0` and variance `1` at every timestep $t$, making optimization well-conditioned across all 1,000 noise levels.
2. **Sharpness at high noise**: At $t=850$, predicting $x_0$ directly forces the network to guess an entire image from faint clues, producing blurry averages. Predicting $\epsilon$ lets the reverse sampler subtract just a controlled fraction of noise and refine details gradually.
3. **Algebraic equivalence**: Once $\hat{\epsilon}$ is predicted, $\hat{x}_0$ can always be recovered via $\hat{x}_0 = (x_t - \sqrt{1 - \bar{\alpha}_t}\,\hat{\epsilon}) / \sqrt{\bar{\alpha}_t}$.

- **Code reference**: `src/minipixel/training.py` (`compute_ddpm_loss`).

---

## 6. What Is a U-Net?

A **U-Net** is a symmetric encoder–bottleneck–decoder convolutional network shaped like the letter "U". It compresses spatial resolution (`16×16 → 8×8 → 4×4`) to understand the whole scene, then expands back (`4×4 → 8×8 → 16×16`) to produce a pixel-accurate noise tensor `[B, 3, 16, 16]`.

### Measured Tensor Shapes in `MiniUNet` (`base_channels=64`, `4,341,571` params)

```text
Input x_t           : [B, 3,   16, 16]
Timestep emb        : [B, 128]
init_conv           : [B, 64,  16, 16]
Encoder Stage 0     : [B, 64,  16, 16]  ──skip_0──┐
Downsample 0        : [B, 64,   8,  8]            │
Encoder Stage 1     : [B, 128,  8,  8]  ──skip_1──┼──┐
Downsample 1        : [B, 128,  4,  4]            │  │
Encoder Stage 2     : [B, 128,  4,  4]  ──skip_2──┼──┼──┐
Bottleneck          : [B, 128,  4,  4]            │  │  │
Decoder Stage 0 cat : [B, 256,  4,  4] ◄──────────┼──┼──┘
Upsample 0          : [B, 128,  8,  8]            │  │
Decoder Stage 1 cat : [B, 256,  8,  8] ◄──────────┼──┘
Upsample 1          : [B, 128, 16, 16]            │
Decoder Stage 2 cat : [B, 192, 16, 16] ◄──────────┘
Output pred_noise   : [B, 3,   16, 16]
```

- **Code reference**: `src/minipixel/model.py` (`MiniUNet`), `scripts/inspect_unet.py`.

---

## 7. What Are Convolutional Layers?

A **2D convolution (`Conv2d`)** slides small learnable filter kernels (here `3×3`) across every spatial position $(y, x)$ of the feature map.

- At each location, a `3×3` filter multiplies its `9 × C_in` weights against the local `3×3` pixel neighborhood across all `C_in` input channels, sums them, and adds a bias.
- With `kernel_size=3, padding=1, stride=1`, output width and height stay unchanged (`16×16 → 16×16`).
- With `stride=2` (`Downsample`), the filter steps 2 pixels at a time, halving spatial size (`16×16 → 8×8`, `8×8 → 4×4`).
- Paired with **GroupNorm** (normalizing channel groups independently per sample, so `batch_size=1` works identically to `batch_size=64`) and **SiLU** ($\text{SiLU}(x) = x \cdot \sigma(x)$).
- **Code reference**: `src/minipixel/model.py` (`ResBlock`, `Downsample`, `Upsample`, `resolve_num_groups`).

---

## 8. What Are Skip Connections?

MiniPixel's U-Net uses **two types of skip connections**:

1. **U-Net encoder-to-decoder skip connections (`torch.cat([h, skip], dim=1)`)**:
   - Concatenate saved encoder feature maps (`16×16` and `8×8`) directly onto the decoder feature maps at the same resolution.
   - Without them, fine pixel edges lost during `16×16 → 4×4` compression could never be recovered cleanly.
2. **Residual skip connections inside `ResBlock` (`h + skip(x)`)**:
   - Add the block's input directly to its output so gradients flow cleanly backward without vanishing.
- **Code reference**: `src/minipixel/model.py` (`ResBlock.forward`, `MiniUNet.forward_with_trace`).

---

## 9. What Are Timestep Embeddings?

Because one U-Net handles all 1,000 noise levels ($t=0$ to $t=999$), it must know *how noisy* the current input $x_t$ is.

1. **Sinusoidal encoding (`SinusoidalTimeEmbedding`)**: Maps integer $t$ into a `[B, 64]` vector of sine and cosine waves across geometrically spaced frequencies $\omega_i = 10000^{-2i/(d-2)}$—giving every timestep a smooth, unique multi-scale signature.
2. **Time MLP + projection**: A 2-layer MLP (`64 → 128 → 128`) transforms the sinusoidal signature, and each `ResBlock` projects `[B, 128] → [B, C_out, 1, 1]` and adds it across every spatial pixel.
- **Numerical intuition**: At $t=10$, `time_proj` tells `ResBlock`s to subtract tiny high-frequency grain; at $t=800$, it tells them to build coarse global object shapes.
- **Code reference**: `src/minipixel/model.py` (`SinusoidalTimeEmbedding`, `MiniUNet.time_embedding`, `ResBlock.time_proj`).

---

## 10. What Is a Loss Function?

A **loss function** turns the model's prediction error across a batch into a single scalar number that the optimizer minimizes.

MiniPixel AI uses the standard DDPM **Mean Squared Error (MSE)** loss:

$$\mathcal{L}(\theta) = \frac{1}{B \cdot 3 \cdot 16 \cdot 16}\sum_{b,c,h,w} \left(\epsilon_{b,c,h,w} - \hat{\epsilon}_\theta(x_t, t)_{b,c,h,w}\right)^2$$

- **Numerical example**: If true noise at one pixel is `0.80` and predicted noise is `0.50`, squared error is $(0.80 - 0.50)^2 = 0.09$.
- **Measured training progress**: On CIFAR-10 `16×16`, loss started around `~1.0` (untrained random output has MSE equal to unit Gaussian variance) and dropped to `0.0458` (train) / `0.0459` (EMA validation) by Epoch 25.
- **Code reference**: `src/minipixel/training.py` (`compute_ddpm_loss`).

---

## 11. What Is Backpropagation?

**Backpropagation** computes how each of the `4,341,571` weights inside `MiniUNet` affects the scalar MSE loss using the calculus chain rule, moving backward from `out_conv` to `init_conv` and `time_embedding`.

1. Forward pass computes `pred_noise` and `loss`, caching intermediate activations (`~200 MiB` peak VRAM at `batch=32`).
2. `loss.backward()` populates `param.grad` ($\frac{\partial \mathcal{L}}{\partial w}$) for every trainable tensor.
3. Gradient clipping (`max_norm=1.0`) prevents rare large spikes from destabilizing training.
4. `AdamW` updates weights using momentum + adaptive per-weight step sizes (`lr=2e-4`, `weight_decay=1e-4`), and **EMA** updates shadow weights ($\theta_{\text{ema}} \leftarrow 0.999\,\theta_{\text{ema}} + 0.001\,\theta$).
- **Code reference**: `src/minipixel/training.py` (`ddpm_train_step`, `train_one_epoch`, `ExponentialMovingAverage`).

---

## 12. What Is Reverse Diffusion?

**Reverse diffusion** walks backward from $t = T - 1$ (`999`) down to $t = 0$, modeling $p_\theta(x_{t-1} \mid x_t)$ as a Gaussian whose mean depends on the U-Net's noise prediction:

1. Estimate $\hat{x}_0 = \text{clamp}\!\left(\frac{x_t - \sqrt{1 - \bar{\alpha}_t}\,\hat{\epsilon}}{\sqrt{\bar{\alpha}_t}}, -1, 1\right)$
2. Compute posterior mean:
   $$\tilde{\mu}_t(x_t, \hat{x}_0) = \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t}{1 - \bar{\alpha}_t}\,\hat{x}_0 + \frac{\sqrt{\alpha_t}\,(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}\,x_t$$
3. Compute posterior variance $\tilde{\beta}_t = \beta_t \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}$
4. Sample $x_{t-1} = \tilde{\mu}_t + \sqrt{\tilde{\beta}_t}\,z$ with $z \sim \mathcal{N}(0, I)$ for $t > 0$, and return $\tilde{\mu}_0$ without extra noise at $t = 0$.

- **Code reference**: `src/minipixel/diffusion.py` (`ReverseDiffusion.p_sample_step`, `ReverseDiffusion.sample`).

---

## 13. How Does Random Noise Become an Image?

1. Sample $x_{999} \sim \mathcal{N}(0, I)$ of shape `[B, 3, 16, 16]`.
2. **Early steps ($t=999 \rightarrow 500$)**: The U-Net spots faint statistical asymmetries in the noise and nudges pixels toward broad color zones (sky blue at top, grass green at bottom, dark/light blobs).
3. **Middle steps ($t=500 \rightarrow 100$)**: Global layout locks in—car silhouettes, animal bodies, horizons emerge while stochastic noise $z$ keeps fine textures varied.
4. **Final steps ($t=100 \rightarrow 0$)**: Only tiny residual grain remains; the U-Net sharpens pixel boundaries and outputs clean values in `[-1, 1]`, which `tensor_to_pil()` maps back to `[0, 255]` RGB PNGs.
- **Visual proof**: See `outputs/samples/reverse_diffusion_steps.png` generated by `scripts/inspect_reverse_diffusion.py`.

---

## 14. What Is a Model Checkpoint?

A **model checkpoint** is a serialized snapshot on disk (`*.pt`) containing everything needed to evaluate, generate images, or resume interrupted training cleanly:

- `model_state_dict`: Live training weights (`~16.6 MiB`)
- `ema_state_dict`: Smoothed EMA shadow weights used for validation & generation (`~16.6 MiB`)
- `optimizer_state_dict`: AdamW first & second moment buffers (`~33.1 MiB`)
- `epoch`, `global_step`, `best_val_loss`, `config`, `history`, and `rng_states` (`~66.5 MiB` total per full checkpoint)

MiniPixel AI keeps `latest.pt` (every epoch + `Ctrl+C`), `best.pt` (updated *only* when validation loss improves), and periodic `epoch_XXXX.pt` snapshots.
- **Code reference**: `src/minipixel/training.py` (`save_training_checkpoint`, `load_training_checkpoint`).

---

## 15. How Do We Evaluate a Generated Image?

Evaluating a generative model requires combining **quantitative tracking** with **visual inspection** because **low training loss alone does not guarantee good image quality**:

- **Why low training loss can mislead**:
  - MSE loss measures average pixel noise-prediction accuracy across all timesteps—most of which are heavily noised (`t > 300`) where predicting zero/mean error is already small.
  - A model can overfit training examples (memorizing the dataset) and have low training loss while failing to generate diverse new samples, or plateau on fine high-frequency details (`t < 50`) that barely change average MSE.
- **Why generated images may look blurry, random, repetitive, or unrealistic**:
  - **Blurry**: `16×16` resolution only has `256` pixels per channel, and under-trained models average uncertain pixel regions.
  - **Random/incoherent**: Early checkpoints (e.g., Epoch 5) haven't learned global object structure yet, or `clip_denoised` / schedule mismatch occurs.
  - **Repetitive (mode collapse)**: Training too long on a tiny dataset without augmentation or diversity checks.
  - **Unrealistic**: An unconditional `4.34M`-parameter model learning all 10 CIFAR-10 categories simultaneously at `16×16` sometimes blends features across categories.
- **What MiniPixel AI tracks in `scripts/evaluate.py`**:
  - Train & EMA validation loss across epochs (`outputs/logs/train_log.csv`)
  - Fixed-seed sample progression across checkpoints (`outputs/samples/checkpoint_progression.png`)
  - Parameter count, checkpoint size (`MiB`), inference speed (`s`), peak GPU VRAM (`MiB`), and sample pixel mean/std (`outputs/logs/evaluation_report.json`)
- **Code reference**: `src/minipixel/evaluation.py`, `scripts/evaluate.py`, `generate.py`.
