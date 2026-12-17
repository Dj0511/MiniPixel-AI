"""Milestone 4: Visualize DDPM forward diffusion on a single 16x16 CIFAR-10 image.

Run from the project root:
    python scripts/visualize_forward_diffusion.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minipixel.config import recommend_config  # noqa: E402
from minipixel.data import build_image_transform, load_raw_cifar10, tensor_to_pil  # noqa: E402
from minipixel.diffusion import ForwardDiffusion  # noqa: E402

DEFAULT_TIMESTEPS = (0, 50, 100, 250, 500, 750, 999)


def save_forward_diffusion_strip(
    clean_image: torch.Tensor,
    noisy_images: torch.Tensor,
    timesteps: tuple[int, ...],
    output_path: Path,
    class_label: str,
) -> Path:
    """Save a labeled strip showing clean x_0 and noised x_t across timesteps."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panels = [clean_image] + [noisy_images[i] for i in range(len(timesteps))]
    titles = ["Clean x_0"] + [f"t = {t}" for t in timesteps]

    cell = 128
    pad = 12
    header_h = 34
    footer_h = 28
    canvas_w = len(panels) * (cell + pad) + pad
    canvas_h = header_h + cell + footer_h + 2 * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(22, 22, 26))
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (pad, 8),
        f"Forward Diffusion on 16x16 RGB Image (class: {class_label})",
        fill=(240, 240, 240),
    )

    for idx, (tensor, title) in enumerate(zip(panels, titles)):
        x = pad + idx * (cell + pad)
        y = header_h + pad
        pil_16 = tensor_to_pil(tensor)
        canvas.paste(pil_16.resize((cell, cell), Image.Resampling.NEAREST), (x, y))
        draw.text((x, y + cell + 6), title, fill=(195, 220, 255))

    canvas.save(output_path, format="PNG")
    return output_path


def main() -> int:
    """Compute forward noising across key timesteps and save visualization."""
    cfg = recommend_config()
    cfg.paths.ensure_dirs()
    device = torch.device(cfg.resources.device)

    raw_train, _ = load_raw_cifar10(cfg.paths.data_dir, download=False)
    transform = build_image_transform(image_size=cfg.data.image_size, horizontal_flip=False)

    sample_idx = 0
    raw_img, label_idx = raw_train[sample_idx]
    class_label = raw_train.classes[int(label_idx)]
    x_0 = transform(raw_img).unsqueeze(0).to(device)  # [1, 3, 16, 16]

    forward = ForwardDiffusion.from_config(cfg.diffusion).to(device)
    t_tensor = torch.tensor(DEFAULT_TIMESTEPS, dtype=torch.long, device=device)
    x_0_batch = x_0.repeat(len(DEFAULT_TIMESTEPS), 1, 1, 1)

    generator = torch.Generator(device=device).manual_seed(cfg.training.seed)
    shared_noise = torch.randn(x_0.shape, device=device, dtype=x_0.dtype, generator=generator)
    noise_batch = shared_noise.repeat(len(DEFAULT_TIMESTEPS), 1, 1, 1)

    x_t_batch, _ = forward.q_sample(x_0_batch, t_tensor, noise=noise_batch)

    out_path = save_forward_diffusion_strip(
        clean_image=x_0.squeeze(0),
        noisy_images=x_t_batch,
        timesteps=DEFAULT_TIMESTEPS,
        output_path=cfg.paths.samples_dir / "forward_diffusion_steps.png",
        class_label=class_label,
    )

    print("=== MiniPixel AI: Forward Diffusion Inspection ===")
    print(f"Device            : {device}")
    print(f"Schedule          : {cfg.diffusion.beta_schedule} (T={cfg.diffusion.timesteps})")
    print(f"Beta range        : [{cfg.diffusion.beta_start}, {cfg.diffusion.beta_end}]")
    print(f"Input image shape : {tuple(x_0.shape)} (class={class_label})")
    print(f"Noised batch shape: {tuple(x_t_batch.shape)}")
    print(
        "\nStep |   beta_t | alpha_bar | sqrt(ab) | sqrt(1-ab) |   mean(x_t) | std(x_t)"
    )
    print("-" * 78)
    for i, t_val in enumerate(DEFAULT_TIMESTEPS):
        beta_t = float(forward.schedule.betas[t_val])
        alpha_bar = float(forward.schedule.alphas_cumprod[t_val])
        s_ab = float(forward.schedule.sqrt_alphas_cumprod[t_val])
        s_omab = float(forward.schedule.sqrt_one_minus_alphas_cumprod[t_val])
        mean_xt = float(x_t_batch[i].mean())
        std_xt = float(x_t_batch[i].std())
        print(
            f"{t_val:4d} | {beta_t:8.6f} |  {alpha_bar:8.5f} | {s_ab:8.5f} |   {s_omab:8.5f} | "
            f"{mean_xt:11.4f} | {std_xt:8.4f}"
        )

    print(f"\nSaved visualization: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
