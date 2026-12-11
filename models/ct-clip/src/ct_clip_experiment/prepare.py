"""Method-side geometry: stem volumes become CT-ViT's video layout."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from .config.schema import Size3

__all__ = [
    "pad_or_center_crop_dhw",
    "prepare_volume",
    "prepare_volumes",
]


def pad_or_center_crop_dhw(
    volume: torch.Tensor, target: Sequence[int], value: float = 0.0
) -> torch.Tensor:
    """Pad then centre-crop a ``(C, D, H, W)`` volume to ``target`` extents."""
    if volume.ndim != 4:
        raise ValueError(f"expected (C, D, H, W), got {tuple(volume.shape)}")
    if len(target) != 3:
        raise ValueError(f"expected 3-tuple target, got {target!r}")

    target_d, target_h, target_w = (int(v) for v in target)
    _, depth, height, width = volume.shape

    pad_d = max(target_d - depth, 0)
    pad_h = max(target_h - height, 0)
    pad_w = max(target_w - width, 0)
    if pad_d or pad_h or pad_w:
        volume = F.pad(
            volume,
            (
                pad_w // 2,
                pad_w - pad_w // 2,
                pad_h // 2,
                pad_h - pad_h // 2,
                pad_d // 2,
                pad_d - pad_d // 2,
            ),
            value=value,
        )
        _, depth, height, width = volume.shape

    d0 = max((depth - target_d) // 2, 0)
    h0 = max((height - target_h) // 2, 0)
    w0 = max((width - target_w) // 2, 0)
    return volume[:, d0 : d0 + target_d, h0 : h0 + target_h, w0 : w0 + target_w]


def prepare_volume(
    volume: torch.Tensor,
    fov: Size3,
) -> torch.Tensor:
    """One stem volume ``(C, D, H, W)`` -> ``(C, T, H, W)`` for CT-ViT."""
    canvas = pad_or_center_crop_dhw(volume, fov, value=0.0)
    return canvas.permute(0, 3, 1, 2)


def prepare_volumes(images: torch.Tensor, fov: Size3) -> torch.Tensor:
    """Batch stem ``(B, C, D, H, W)`` -> CT-ViT ``(B, C, T, H, W)``."""
    if images.ndim != 5:
        raise ValueError(f"expected (B, C, D, H, W), got {tuple(images.shape)}")
    videos = [prepare_volume(images[i], fov) for i in range(images.shape[0])]
    return torch.stack(videos, dim=0)
