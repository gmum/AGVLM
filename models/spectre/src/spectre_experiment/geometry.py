"""SPECTRE's window grid, as numbers."""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["canvas_size", "window_grid"]

Size3 = tuple[int, int, int]


def window_grid(fov_dhw: Sequence[int], crop_size: Sequence[int]) -> Size3:
    """The window grid over a field of view, in SPECTRE's ``(H, W, D)`` order."""
    lr, ap, si = (int(v) for v in fov_dhw)
    c_h, c_w, c_d = (int(c) for c in crop_size)
    return (
        -(-lr // c_h),
        -(-ap // c_w),
        -(-si // c_d),
    )


def canvas_size(grid: Sequence[int], crop_size: Sequence[int]) -> Size3:
    """The volume the grid tiles, in ``(H, W, D)``."""
    return tuple(
        int(g) * int(c) for g, c in zip(grid, crop_size, strict=True)
    )
