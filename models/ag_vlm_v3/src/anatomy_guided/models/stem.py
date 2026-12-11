"""The maskless input stem: image to grid features, one shared tensor."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..encoder.patch_embed import Size3, as_size3

__all__ = ["ConvStem", "ResidualBlock"]


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ResidualBlock(nn.Module):
    """``x + ConvNormAct(ConvNormAct(x))`` at a fixed resolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _group_count(channels)
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ConvStem(nn.Module):
    """``(B, 1, D, H, W) -> (B, channels, D', H', W')`` at the token grid."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 48,
        patch_size: Size3 = (8, 8, 8),
        blocks: int = 2,
    ) -> None:
        super().__init__()
        self.patch_size = as_size3(patch_size)
        self.proj = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.blocks = nn.ModuleList(ResidualBlock(out_channels) for _ in range(blocks))
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv3d):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.proj(image)
        for block in self.blocks:
            features = block(features)
        return features
