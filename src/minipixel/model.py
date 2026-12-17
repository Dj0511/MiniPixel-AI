"""Lightweight U-Net architecture for 16x16 DDPM noise prediction (Milestone 5).

Predicts the Gaussian noise epsilon added to a noisy 16x16 RGB image x_t
conditioned on the diffusion timestep t.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn

from minipixel.config import ModelConfig


def resolve_num_groups(num_channels: int, max_groups: int = 32) -> int:
    """Choose the largest divisor of num_channels <= max_groups for GroupNorm."""
    for groups in range(min(max_groups, num_channels), 0, -1):
        if num_channels % groups == 0:
            return groups
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    """Encode 1D integer timesteps [B] into sinusoidal feature vectors [B, dim]."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim < 2:
            raise ValueError(f"SinusoidalTimeEmbedding dim must be >= 2, got {dim}")
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        if timesteps.ndim != 1:
            raise ValueError(
                f"Expected 1D timesteps tensor [B], got shape {tuple(timesteps.shape)}"
            )

        half_dim = self.dim // 2
        device = timesteps.device
        # Frequencies follow Transformer / DDPM log-spaced geometric progression
        exponent = -math.log(10000.0) * torch.arange(
            half_dim, device=device, dtype=torch.float32
        ) / max(half_dim - 1, 1)
        freqs = torch.exp(exponent)
        args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)  # [B, half_dim]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [B, 2 * half_dim]
        if self.dim % 2 == 1:
            emb = nn.functional.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    """Convolutional residual block with GroupNorm, SiLU, and timestep injection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embed_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(resolve_num_groups(in_channels), in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embed_dim, out_channels),
        )

        self.norm2 = nn.GroupNorm(resolve_num_groups(out_channels), out_channels)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        # Project [B, time_embed_dim] -> [B, out_channels, 1, 1] and broadcast over H, W
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.conv2(self.dropout(self.act2(self.norm2(h))))
        return h + self.skip(x)


class Downsample(nn.Module):
    """Halve spatial resolution (H, W) -> (H/2, W/2) using strided 3x3 convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Double spatial resolution (H, W) -> (2H, 2W) using nearest upsampling + 3x3 conv."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.up(x))


class MiniUNet(nn.Module):
    """Compact time-conditioned U-Net for 16x16 RGB DDPM noise prediction."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 64,
        channel_mults: Iterable[int] = (1, 2, 2),
        num_res_blocks: int = 2,
        time_embed_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        mults = tuple(channel_mults)
        if not mults:
            raise ValueError("channel_mults must be non-empty")
        if num_res_blocks < 1:
            raise ValueError(f"num_res_blocks must be >= 1, got {num_res_blocks}")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.channel_mults = mults
        self.num_res_blocks = num_res_blocks
        self.downsample_factor = 2 ** (len(mults) - 1)

        # 1. Timestep embedding MLP
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # 2. Input projection
        self.init_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        # 3. Encoder stages
        self.encoder_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()

        level_channels = [base_channels * m for m in mults]
        current_ch = base_channels
        for idx, out_ch in enumerate(level_channels):
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(
                    ResBlock(
                        in_channels=current_ch,
                        out_channels=out_ch,
                        time_embed_dim=time_embed_dim,
                        dropout=dropout,
                    )
                )
                current_ch = out_ch
            self.encoder_blocks.append(blocks)
            if idx < len(level_channels) - 1:
                self.downsamplers.append(Downsample(current_ch))
            else:
                self.downsamplers.append(nn.Identity())

        # 4. Bottleneck at lowest spatial resolution (4x4 for 16x16 input with 2 downsamples)
        self.bottleneck = nn.ModuleList(
            [
                ResBlock(current_ch, current_ch, time_embed_dim, dropout=dropout),
                ResBlock(current_ch, current_ch, time_embed_dim, dropout=dropout),
            ]
        )

        # 5. Decoder stages (reverse order, concatenating encoder skip features)
        self.decoder_blocks = nn.ModuleList()
        self.upsamplers = nn.ModuleList()

        for idx in reversed(range(len(level_channels))):
            skip_ch = level_channels[idx]
            out_ch = level_channels[idx]
            blocks = nn.ModuleList()
            for block_idx in range(num_res_blocks):
                block_in = current_ch + skip_ch if block_idx == 0 else out_ch
                blocks.append(
                    ResBlock(
                        in_channels=block_in,
                        out_channels=out_ch,
                        time_embed_dim=time_embed_dim,
                        dropout=dropout,
                    )
                )
                current_ch = out_ch
            self.decoder_blocks.append(blocks)
            if idx > 0:
                self.upsamplers.append(Upsample(current_ch))
            else:
                self.upsamplers.append(nn.Identity())

        # 6. Output head predicting noise [B, out_channels, 16, 16]
        self.out_norm = nn.GroupNorm(resolve_num_groups(current_ch), current_ch)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(current_ch, out_channels, kernel_size=3, padding=1)

    @classmethod
    def from_config(cls, cfg: ModelConfig) -> "MiniUNet":
        """Instantiate MiniUNet from a ModelConfig."""
        return cls(
            in_channels=cfg.in_channels,
            out_channels=cfg.out_channels,
            base_channels=cfg.base_channels,
            channel_mults=cfg.channel_mults,
            num_res_blocks=cfg.num_res_blocks,
            time_embed_dim=cfg.time_embed_dim,
            dropout=cfg.dropout,
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict noise tensor matching x's spatial and channel dimensions."""
        h, _ = self.forward_with_trace(x, t, record_trace=False)
        return h

    def forward_with_trace(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        record_trace: bool = True,
    ) -> tuple[torch.Tensor, list[tuple[str, tuple[int, ...]]]]:
        """Run forward pass and optionally return tensor shapes at each stage."""
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected x of shape [B, {self.in_channels}, H, W], got {tuple(x.shape)}"
            )
        if t.ndim != 1 or t.shape[0] != x.shape[0]:
            raise ValueError(
                f"Expected t of shape [{x.shape[0]}], got {tuple(t.shape)}"
            )
        height, width = x.shape[2], x.shape[3]
        if height % self.downsample_factor != 0 or width % self.downsample_factor != 0:
            raise ValueError(
                f"Spatial size ({height}, {width}) must be divisible by {self.downsample_factor}"
            )

        trace: list[tuple[str, tuple[int, ...]]] = []

        def _log(stage: str, tensor: torch.Tensor) -> None:
            if record_trace:
                trace.append((stage, tuple(tensor.shape)))

        _log("input_x", x)
        t_emb = self.time_embedding(t)
        _log("time_embedding", t_emb)

        h = self.init_conv(x)
        _log("init_conv", h)

        skips: list[torch.Tensor] = []
        for idx, (blocks, down) in enumerate(zip(self.encoder_blocks, self.downsamplers)):
            for block in blocks:
                h = block(h, t_emb)
            skips.append(h)
            _log(f"encoder_stage_{idx}_skip", h)
            h = down(h)
            if not isinstance(down, nn.Identity):
                _log(f"downsample_{idx}", h)

        for idx, block in enumerate(self.bottleneck):
            h = block(h, t_emb)
        _log("bottleneck", h)

        for idx, (blocks, up) in enumerate(zip(self.decoder_blocks, self.upsamplers)):
            skip = skips.pop()
            h = torch.cat([h, skip], dim=1)
            _log(f"decoder_stage_{idx}_concat", h)
            for block in blocks:
                h = block(h, t_emb)
            _log(f"decoder_stage_{idx}_out", h)
            h = up(h)
            if not isinstance(up, nn.Identity):
                _log(f"upsample_{idx}", h)

        h = self.out_conv(self.out_act(self.out_norm(h)))
        _log("output_pred_noise", h)
        return h, trace


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params) for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
