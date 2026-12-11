"""A single-layer segmentation head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SegHead"]


class SegHead(nn.Module):
    """Fuse scattered token features with the stem grid, then one convolution."""

    def __init__(
        self,
        *,
        bottleneck_channels: int,
        stem_channels: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        if bottleneck_channels <= 0 or stem_channels <= 0 or num_classes <= 0:
            raise ValueError("decoder channel and class counts must be positive")
        self.proj = nn.Conv3d(
            bottleneck_channels + stem_channels, num_classes, kernel_size=1
        )

    def forward(
        self, bottleneck: torch.Tensor, stem: torch.Tensor
    ) -> torch.Tensor:
        """``(B, C_b, …)`` + ``(B, C_s, …)`` → class logits on the stem grid."""
        if bottleneck.ndim != 5 or stem.ndim != 5:
            raise ValueError(
                "expected 5D bottleneck and stem "
                f"(B,C,D,H,W); got {tuple(bottleneck.shape)} and {tuple(stem.shape)}"
            )
        if tuple(bottleneck.shape[2:]) != tuple(stem.shape[2:]):
            bottleneck = F.interpolate(
                bottleneck,
                size=tuple(stem.shape[2:]),
                mode="trilinear",
                align_corners=False,
            )
        return self.proj(torch.cat([bottleneck, stem], dim=1))
