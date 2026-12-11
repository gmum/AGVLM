"""Method-side geometry: stem volumes become Merlin's fixed ROI."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

__all__ = [
    "MERLIN_ROI",
    "MERLIN_ROI_MM",
    "pad_or_center_crop_dhw",
    "prepare_volume",
    "prepare_volumes",
]

MERLIN_ROI_MM = (336.0, 336.0, 480.0)

MERLIN_ROI: tuple[int, int, int] = (224, 224, 320)

Size3 = tuple[int, int, int]


def pad_or_center_crop_dhw(
    volume: torch.Tensor, target: Sequence[int]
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
        )
        _, depth, height, width = volume.shape

    d0 = max((depth - target_d) // 2, 0)
    h0 = max((height - target_h) // 2, 0)
    w0 = max((width - target_w) // 2, 0)
    return volume[:, d0 : d0 + target_d, h0 : h0 + target_h, w0 : w0 + target_w]


def prepare_volume(
    volume: torch.Tensor,
    merlin_size: Sequence[int] = MERLIN_ROI,
) -> torch.Tensor:
    """One stem volume ``(C, D, H, W)`` -> Merlin's ROI, in the same axes."""
    if len(merlin_size) != 3:
        raise ValueError(f"expected merlin_size (LR, AP, SI), got {merlin_size!r}")
    return pad_or_center_crop_dhw(volume, merlin_size)


def prepare_volumes(
    images: torch.Tensor,
    merlin_size: Sequence[int] = MERLIN_ROI,
) -> torch.Tensor:
    """Batch stem ``(B, C, D, H, W)`` -> the ROI, in the same axes."""
    if images.ndim != 5:
        raise ValueError(f"expected (B, C, D, H, W), got {tuple(images.shape)}")
    prepared = [
        prepare_volume(images[i], merlin_size=merlin_size)
        for i in range(images.shape[0])
    ]
    return torch.stack(prepared, dim=0)
