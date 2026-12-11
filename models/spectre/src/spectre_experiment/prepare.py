"""Method-side geometry: stem volumes become SPECTRE's window grid."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from spectre.windowing import grid_patch

from .geometry import canvas_size, window_grid

__all__ = [
    "canvas_size",
    "pad_to_canvas",
    "prepare_volume",
    "prepare_volumes",
    "window_grid",
]

Size3 = tuple[int, int, int]


def pad_to_canvas(
    volume: torch.Tensor, canvas: Sequence[int], value: float = 0.0
) -> torch.Tensor:
    """Pad a ``(C, H, W, D)`` volume to the canvas, centred, with air."""
    if volume.ndim != 4:
        raise ValueError(f"expected (C, H, W, D), got {tuple(volume.shape)}")
    target = tuple(int(v) for v in canvas)
    current = tuple(int(v) for v in volume.shape[1:])
    pads: list[int] = []
    for size, want in reversed(list(zip(current, target, strict=True))):
        missing = max(want - size, 0)
        pads.extend([missing // 2, missing - missing // 2])
    if not any(pads):
        return volume
    return F.pad(volume, pads, value=value)


def prepare_volume(
    volume: torch.Tensor,
    crop_size: Sequence[int] = (64, 64, 64),
    grid_size: Sequence[int] = (6, 5, 6),
) -> tuple[torch.Tensor, Size3]:
    """One stem volume ``(C, D, H, W)`` -> crops ``(N, C, cH, cW, cD)`` and the grid."""
    padded = pad_to_canvas(volume, canvas_size(grid_size, crop_size))
    crops, grid = grid_patch(padded, crop_size)
    return crops, (int(grid[0]), int(grid[1]), int(grid[2]))


def prepare_volumes(
    images: torch.Tensor,
    crop_size: Sequence[int] = (64, 64, 64),
    grid_size: Sequence[int] = (6, 5, 6),
) -> tuple[torch.Tensor, Size3]:
    """Batch ``(B, C, D, H, W)`` -> ``(B, N, C, cH, cW, cD)`` and the grid."""
    if images.ndim != 5:
        raise ValueError(f"expected (B, C, D, H, W), got {tuple(images.shape)}")

    crops_list: list[torch.Tensor] = []
    grids: list[Size3] = []
    for index in range(images.shape[0]):
        crops, grid = prepare_volume(
            images[index], crop_size=crop_size, grid_size=grid_size
        )
        crops_list.append(crops)
        grids.append(grid)

    grid0 = grids[0]
    if any(grid != grid0 for grid in grids):
        raise ValueError(
            f"batch studies resolved to different SPECTRE grids {grids}; the "
            "grid is the field of view's and cannot vary inside a batch"
        )
    return torch.stack(crops_list, dim=0), grid0
