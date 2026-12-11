"""Patch embedding: a strided 3D convolution that also flattens to a sequence."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from einops import rearrange

from .curves import zorder_perm

__all__ = [
    "ADAPTIVE_EDGES",
    "LAYOUT_KEYS",
    "ORDERS",
    "PatchEmbedding3D",
    "as_size3",
    "check_layout",
    "check_order",
    "flatten_tokens",
    "inverse",
    "raster_index",
    "token_grid",
]

Size3 = tuple[int, int, int]

ORDERS = ("idiomatic", "channel_major", "zcurve")

ADAPTIVE_EDGES = (4, 8, 16, 32)

LAYOUT_KEYS = ("tier", "slot", "center", "organ", "valid", "grid", "extent")


def check_layout(layout: dict[str, Any]) -> dict[str, Any]:
    """Validate a ``token_layout`` and return it, so a bad one fails on entry."""
    missing = [key for key in LAYOUT_KEYS if key not in layout]
    if missing:
        raise ValueError(f"token_layout is missing {missing}; expected {LAYOUT_KEYS}")
    if len(layout["grid"]) != len(ADAPTIVE_EDGES):
        raise ValueError(
            f"token_layout grid lists {len(layout['grid'])} tiers, "
            f"expected {len(ADAPTIVE_EDGES)}"
        )
    return layout


def check_order(order: str) -> str:
    """Validate a ``raster_order`` value."""
    if order not in ORDERS:
        raise ValueError(
            f"unknown raster_order {order!r}; expected one of {list(ORDERS)}"
        )
    return order


def as_size3(value: Sequence[int | float]) -> Size3:
    """Coerce a 3-element numeric sequence to a validated ``Size3``."""
    triple = tuple(int(v) for v in value)
    if len(triple) != 3:
        raise ValueError(f"expected 3 values, got {len(triple)}: {value!r}")
    return triple  # type: ignore[return-value]


def token_grid(img_size: Size3, patch_size: Size3) -> Size3:
    """Token grid of ``img_size`` under ``patch_size`` (floor per axis)."""
    d, h, w = img_size
    pd, ph, pw = patch_size
    return (d // pd, h // ph, w // pw)


def flatten_tokens(x: torch.Tensor, order: str = "idiomatic") -> torch.Tensor:
    """``(B, C, D, H, W) -> (B, L, C)`` in the requested token order."""
    if order == "channel_major":
        return x.flatten(start_dim=2).transpose(1, 2)
    check_order(order)
    tokens = rearrange(x, "b c d h w -> b (w h d) c")
    if order == "zcurve":
        perm = zorder_perm(raster_index(as_size3(x.shape[2:]), "idiomatic"))
        return tokens.index_select(1, perm.to(x.device))
    return tokens


def inverse(
    tokens: torch.Tensor, grid: Size3, order: str = "idiomatic"
) -> torch.Tensor:
    """``(B, L, C) -> (B, C, D', H', W')``; inverse of :func:`flatten_tokens`."""
    b, _, c = tokens.shape
    d, h, w = grid
    if order == "channel_major":
        return tokens.transpose(1, 2).reshape(b, c, d, h, w)
    check_order(order)
    if order == "zcurve":
        perm = zorder_perm(raster_index(grid, "idiomatic"))
        idiomatic = tokens.new_empty(b, c, tokens.shape[1])
        idiomatic.index_copy_(2, perm.to(tokens.device), tokens.transpose(1, 2))
        return idiomatic.reshape(b, c, w, h, d).permute(0, 1, 4, 3, 2)
    return tokens.transpose(1, 2).reshape(b, c, w, h, d).permute(0, 1, 4, 3, 2)


def raster_index(grid: Size3, order: str = "idiomatic") -> torch.Tensor:
    """``(D' * H' * W', 3)`` LongTensor: token id -> ``(d, h, w)``."""
    d, h, w = grid
    ids = torch.arange(d * h * w)
    if order == "channel_major":
        return torch.stack([ids // (h * w), (ids // w) % h, ids % w], dim=1)
    check_order(order)
    coords = torch.stack([ids % d, (ids // d) % h, ids // (d * h)], dim=1)
    if order == "zcurve":
        return coords.index_select(0, zorder_perm(coords))
    return coords


class PatchEmbedding3D(nn.Module):
    """Non-overlapping 3D patches with one strided ``Conv3d``."""

    def __init__(
        self,
        in_channels: int = 1,
        embed_dim: int = 192,
        patch_size: Size3 = (16, 16, 32),
        order: str = "idiomatic",
    ) -> None:
        super().__init__()
        self.patch_size = as_size3(patch_size)
        self.order = check_order(order)
        self.proj = nn.Conv3d(
            in_channels,
            embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

    def forward(
        self,
        x: torch.Tensor,
        token_layout: dict[str, object] | None = None,
        features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Size3]:
        """``(B, C, D, H, W) -> ((B, L, embed_dim), grid)``."""
        del token_layout, features
        x = self.proj(x)
        grid = as_size3((x.shape[2], x.shape[3], x.shape[4]))
        return flatten_tokens(x, self.order), grid
