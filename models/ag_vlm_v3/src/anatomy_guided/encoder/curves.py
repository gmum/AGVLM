"""Z-order geometry for the token grid."""

from __future__ import annotations

import torch

__all__ = ["MORTON_MAX", "morton3", "zorder_perm"]

MORTON_MAX = 1024


def morton3(d: torch.Tensor, h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Vectorised 3D Morton (Z-order) key for coordinates below 1024."""
    for axis in (d, h, w):
        if axis.numel() and int(axis.max()) >= MORTON_MAX:
            raise ValueError(
                f"morton3 supports coordinates < {MORTON_MAX}; the token grid is "
                f"too large for a 3D Morton key"
            )

    def spread(x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.int64) & 0x3FF
        x = (x | (x << 16)) & 0x030000FF
        x = (x | (x << 8)) & 0x0300F00F
        x = (x | (x << 4)) & 0x030C30C3
        return (x | (x << 2)) & 0x09249249

    return spread(d) | (spread(h) << 1) | (spread(w) << 2)


def zorder_perm(coords: torch.Tensor) -> torch.Tensor:
    """``(L, 3)`` raster-ordered coords -> ``(L,)`` ids sorted by Morton key."""
    keys = morton3(coords[:, 0], coords[:, 1], coords[:, 2])
    return torch.argsort(keys)
