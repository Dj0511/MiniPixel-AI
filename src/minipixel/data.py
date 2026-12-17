"""Dataset loading, split management, and raw inspection for MiniPixel AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import transforms
from torchvision.datasets import CIFAR10

from minipixel.config import ProjectConfig


@dataclass(frozen=True)
class RawDatasetSummary:
    """Summary statistics of the raw downloaded CIFAR-10 dataset."""

    train_total: int
    train_split_count: int
    val_split_count: int
    test_count: int
    image_width: int
    image_height: int
    channels: int
    raw_array_shape: tuple[int, ...]
    raw_dtype: str
    pixel_min: int
    pixel_max: int
    classes: tuple[str, ...]


def load_raw_cifar10(
    data_dir: Path,
    download: bool = True,
) -> tuple[CIFAR10, CIFAR10]:
    """Download (if needed) and load raw CIFAR-10 train and test datasets.

    Raw datasets return PIL RGB images without transforms so we can inspect
    the original 32x32 uint8 data before building the Milestone 3 preprocessing
    pipeline.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        train_ds = CIFAR10(root=str(data_dir), train=True, download=download)
        test_ds = CIFAR10(root=str(data_dir), train=False, download=download)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load/download CIFAR-10 into {data_dir}. "
            "Check your internet connection or verify the dataset files."
        ) from exc
    return train_ds, test_ds


def split_train_val(
    train_dataset: Dataset,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[Subset, Subset]:
    """Deterministically split the training dataset into train and validation subsets.

    The test set is intentionally excluded here so it is never used for training
    or hyperparameter tuning.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be between 0 and 1, got {val_fraction}")

    total = len(train_dataset)
    val_size = int(round(total * val_fraction))
    train_size = total - val_size
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        train_dataset, [train_size, val_size], generator=generator
    )
    return train_subset, val_subset


def inspect_raw_dataset(
    train_ds: CIFAR10,
    test_ds: CIFAR10,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> RawDatasetSummary:
    """Compute structural statistics for raw CIFAR-10 train, val, and test splits."""
    train_subset, val_subset = split_train_val(train_ds, val_fraction=val_fraction, seed=seed)

    sample_img, _ = train_ds[0]
    if not isinstance(sample_img, Image.Image):
        raise TypeError(f"Expected PIL.Image.Image from raw CIFAR10, got {type(sample_img)}")

    sample_arr = np.asarray(sample_img)
    height, width, channels = sample_arr.shape

    return RawDatasetSummary(
        train_total=len(train_ds),
        train_split_count=len(train_subset),
        val_split_count=len(val_subset),
        test_count=len(test_ds),
        image_width=width,
        image_height=height,
        channels=channels,
        raw_array_shape=tuple(sample_arr.shape),
        raw_dtype=str(sample_arr.dtype),
        pixel_min=int(train_ds.data.min()),
        pixel_max=int(train_ds.data.max()),
        classes=tuple(train_ds.classes),
    )


def save_raw_sample_grid(
    dataset: CIFAR10,
    output_path: Path,
    num_images: int = 64,
    nrow: int = 8,
    padding: int = 2,
    seed: Optional[int] = 42,
) -> Path:
    """Save a crisp PNG grid of raw CIFAR-10 PIL images without resizing."""
    if num_images <= 0 or nrow <= 0:
        raise ValueError("num_images and nrow must be positive integers")

    count = min(num_images, len(dataset))
    if seed is not None:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(dataset), size=count, replace=False)
    else:
        indices = np.arange(count)

    first_img, _ = dataset[int(indices[0])]
    img_w, img_h = first_img.size
    ncol = nrow
    nrows = (count + ncol - 1) // ncol

    canvas_w = ncol * img_w + (ncol + 1) * padding
    canvas_h = nrows * img_h + (nrows + 1) * padding
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(20, 20, 20))

    for slot, idx in enumerate(indices):
        img, _ = dataset[int(idx)]
        row = slot // ncol
        col = slot % ncol
        x = padding + col * (img_w + padding)
        y = padding + row * (img_h + padding)
        canvas.paste(img, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path


class TransformedSubset(Dataset):
    """Apply an image transform on top of a Dataset/Subset without mutating it."""

    def __init__(self, subset: Dataset, transform: Callable[[Image.Image], torch.Tensor]) -> None:
        self.subset = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, label = self.subset[index]
        return self.transform(image), int(label)


def build_image_transform(
    image_size: int = 16,
    horizontal_flip: bool = False,
) -> transforms.Compose:
    """Build the transform pipeline: 32x32 PIL RGB -> [3, 16, 16] float32 in [-1, 1]."""
    ops: list[Callable] = [
        transforms.Resize(
            (image_size, image_size),
            interpolation=transforms.InterpolationMode.BICUBIC,
            antialias=True,
        ),
    ]
    if horizontal_flip:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )
    return transforms.Compose(ops)


def denormalize_to_01(tensor: torch.Tensor) -> torch.Tensor:
    """Map normalized tensors from [-1, 1] back to [0, 1] for visualization."""
    return ((tensor.clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a single [3, H, W] tensor in [-1, 1] to an exact RGB PIL image."""
    if tensor.ndim != 3 or tensor.shape[0] != 3:
        raise ValueError(f"Expected tensor of shape [3, H, W], got {tuple(tensor.shape)}")
    img_01 = denormalize_to_01(tensor.detach().cpu())
    arr = (img_01.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def create_dataloaders(
    cfg: ProjectConfig,
    download: bool = False,
    horizontal_flip: Optional[bool] = None,
) -> tuple[DataLoader, DataLoader]:
    """Create training and validation DataLoaders with 16x16 [-1, 1] tensors.

    The CIFAR-10 test set is never loaded into these training/validation loaders.
    """
    raw_train, _ = load_raw_cifar10(cfg.paths.data_dir, download=download)
    train_subset, val_subset = split_train_val(
        raw_train,
        val_fraction=cfg.data.val_fraction,
        seed=cfg.data.seed,
    )

    use_flip = cfg.data.horizontal_flip if horizontal_flip is None else horizontal_flip
    train_transform = build_image_transform(
        image_size=cfg.data.image_size,
        horizontal_flip=use_flip,
    )
    val_transform = build_image_transform(
        image_size=cfg.data.image_size,
        horizontal_flip=False,
    )

    train_dataset = TransformedSubset(train_subset, train_transform)
    val_dataset = TransformedSubset(val_subset, val_transform)

    generator = torch.Generator().manual_seed(cfg.training.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.resources.batch_size,
        shuffle=True,
        num_workers=cfg.resources.num_workers,
        pin_memory=cfg.resources.pin_memory,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.resources.batch_size,
        shuffle=False,
        num_workers=cfg.resources.num_workers,
        pin_memory=cfg.resources.pin_memory,
    )
    return train_loader, val_loader


def save_tensor_grid(
    tensors: torch.Tensor,
    output_path: Path,
    nrow: int = 8,
    padding: int = 2,
) -> Path:
    """Save a batch [N, 3, H, W] in [-1, 1] as a crisp PNG grid at native resolution."""
    if tensors.ndim != 4 or tensors.shape[1] != 3:
        raise ValueError(f"Expected [N, 3, H, W] tensor, got {tuple(tensors.shape)}")
    if nrow <= 0:
        raise ValueError("nrow must be positive")

    count, _, img_h, img_w = tensors.shape
    ncol = nrow
    nrows = (count + ncol - 1) // ncol

    canvas_w = ncol * img_w + (ncol + 1) * padding
    canvas_h = nrows * img_h + (nrows + 1) * padding
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(20, 20, 20))

    for slot in range(count):
        pil_img = tensor_to_pil(tensors[slot])
        row = slot // ncol
        col = slot % ncol
        x = padding + col * (img_w + padding)
        y = padding + row * (img_h + padding)
        canvas.paste(pil_img, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path


def save_32_vs_16_comparison(
    raw_dataset: CIFAR10,
    transform: Callable[[Image.Image], torch.Tensor],
    output_path: Path,
    num_images: int = 8,
    seed: int = 42,
) -> Path:
    """Save a side-by-side comparison figure of original 32x32 vs processed 16x16 images."""
    if num_images <= 0:
        raise ValueError("num_images must be positive")

    count = min(num_images, len(raw_dataset))
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(raw_dataset), size=count, replace=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415

        fig, axes = plt.subplots(2, count, figsize=(count * 1.8, 4.0), dpi=150)
        if count == 1:
            axes = np.array([[axes[0]], [axes[1]]])

        for col, idx in enumerate(indices):
            raw_img, label_idx = raw_dataset[int(idx)]
            proc_tensor = transform(raw_img)
            proc_img = tensor_to_pil(proc_tensor)
            class_name = raw_dataset.classes[int(label_idx)]

            axes[0, col].imshow(raw_img, interpolation="nearest")
            axes[0, col].set_title(f"{class_name}\n32x32", fontsize=8)
            axes[0, col].axis("off")

            axes[1, col].imshow(proc_img, interpolation="nearest")
            axes[1, col].set_title("16x16\n[-1, 1]", fontsize=8)
            axes[1, col].axis("off")

        axes[0, 0].set_ylabel("Raw 32x32", fontsize=9)
        axes[1, 0].set_ylabel("Processed 16x16", fontsize=9)
        fig.suptitle("CIFAR-10 Preprocessing: Raw 32x32 vs Normalized 16x16", fontsize=11)
        fig.tight_layout()
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return output_path
    except ImportError:
        pass

    # Pure-PIL fallback when matplotlib is not installed:
    # Display each 32x32 (4x nearest) above its 16x16 (8x nearest) so pixels stay crisp.
    cell = 128
    pad = 12
    label_h = 28
    left_margin = 96
    canvas_w = left_margin + count * (cell + pad) + pad
    canvas_h = 2 * (cell + label_h) + 3 * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    draw.text((10, pad + label_h + cell // 2 - 6), "Raw\n32x32", fill=(230, 230, 230))
    draw.text(
        (10, 2 * pad + label_h + cell + label_h + cell // 2 - 6),
        "Processed\n16x16",
        fill=(230, 230, 230),
    )

    for col, idx in enumerate(indices):
        raw_img, label_idx = raw_dataset[int(idx)]
        proc_img = tensor_to_pil(transform(raw_img))
        class_name = raw_dataset.classes[int(label_idx)]

        x = left_margin + col * (cell + pad)
        y_top = pad
        draw.text((x, y_top), f"{class_name} (32x32)", fill=(220, 220, 220))
        canvas.paste(raw_img.resize((cell, cell), Image.Resampling.NEAREST), (x, y_top + label_h))

        y_bot = 2 * pad + label_h + cell
        draw.text((x, y_bot), "16x16 [-1, 1]", fill=(180, 220, 255))
        canvas.paste(proc_img.resize((cell, cell), Image.Resampling.NEAREST), (x, y_bot + label_h))

    canvas.save(output_path, format="PNG")
    return output_path
