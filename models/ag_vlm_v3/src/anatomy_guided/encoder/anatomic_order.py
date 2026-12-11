"""Organ-contiguous scan order for a study's tokens."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from .curves import morton3
from .patch_embed import ADAPTIVE_EDGES, Size3, check_layout, raster_index

__all__ = [
    "adaptive_organ_scan_order",
    "block_morton_keys",
    "compact_adaptive_organ_scan_order",
    "invert",
    "load_order_file",
    "organ_scan_order",
    "to_raster",
]

_MORTON_BITS = 30


def load_order_file(path: str | Path, n_organs: int) -> tuple[int, ...]:
    """Read a 1-based organ order written by a ``derive*`` script."""
    from ..config.paths import resolve_path

    resolved = resolve_path(str(path)).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"organ order file not found: {resolved}")
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    order = [int(x) for x in payload["order"]]
    if sorted(order) != list(range(1, n_organs + 1)):
        raise ValueError(
            f"organ order {order} is not a permutation of 1..{n_organs}; it was "
            f"derived for a different organ vocabulary"
        )
    return tuple(order)


def _run_order(
    organ: torch.Tensor,
    keys: torch.Tensor,
    n_organs: int,
    order: tuple[int, ...] | None,
) -> torch.Tensor:
    """``(B, L)`` organ ids and within-run keys -> ``(B, L)`` sequence->raster."""
    rank = torch.where(organ > 0, organ - 1, n_organs)
    if order is not None:
        positions = torch.empty(n_organs, dtype=torch.long, device=organ.device)
        for position, organ_id in enumerate(order):
            positions[int(organ_id) - 1] = position
        rank = torch.where(
            organ > 0,
            positions[rank.clamp(min=0, max=n_organs - 1)],
            torch.full_like(rank, n_organs),
        )
    ordered = rank.to(torch.int64) * (1 << _MORTON_BITS) + keys
    return torch.argsort(ordered, dim=1)


def organ_scan_order(
    token_organ: torch.Tensor,
    grid: Size3,
    n_organs: int,
    order: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """``(B, L)`` dense organ ids in raster order -> ``(B, L)`` sequence->raster."""
    coords = raster_index(grid, "idiomatic").to(token_organ.device)
    keys = morton3(coords[:, 0], coords[:, 1], coords[:, 2])
    return _run_order(token_organ, keys, n_organs, order)


def block_morton_keys(layout: dict[str, Any]) -> torch.Tensor:
    """``(B, L)`` Morton key of each token's block, from where its block starts."""
    check_layout(layout)
    center = layout["center"]
    edges = torch.as_tensor(ADAPTIVE_EDGES, device=center.device)
    start = center - (edges // 2)[layout["tier"]].unsqueeze(-1).to(center.dtype)
    start = start.long()
    return morton3(start[..., 0], start[..., 1], start[..., 2])


def adaptive_organ_scan_order(
    layout: dict[str, Any],
    n_organs: int,
    order: tuple[int, ...] | None = None,
    organ: torch.Tensor | None = None,
) -> torch.Tensor:
    """A partition's tokens, organ by organ: the same rule over a variable partition."""
    organ_ids = layout["organ"] if organ is None else organ
    return _run_order(organ_ids, block_morton_keys(layout), n_organs, order)


def compact_adaptive_organ_scan_order(
    layout: dict[str, Any],
    n_organs: int,
    order: tuple[int, ...] | None = None,
    organ: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A partition's scan with the terminal background run removed."""
    organ_ids = layout["organ"] if organ is None else organ
    perm = _run_order(organ_ids, block_morton_keys(layout), n_organs, order)
    foreground = ((organ_ids > 0) & layout["valid"]).sum(dim=1)
    length = max(1, int(foreground.max().item()))
    positions = torch.arange(length, device=organ_ids.device).expand(
        organ_ids.shape[0], length
    )
    index = torch.gather(perm, 1, positions)
    return index, positions < foreground.unsqueeze(1)


def invert(perm: torch.Tensor) -> torch.Tensor:
    """``(B, L)`` sequence->raster -> ``(B, L)`` raster->sequence."""
    return torch.argsort(perm, dim=1)


def to_raster(x: torch.Tensor, inverse: torch.Tensor) -> torch.Tensor:
    """Gather a token-indexed tensor back into the layout's own order."""
    index = inverse.to(device=x.device, dtype=torch.long)
    return torch.gather(x, 1, index.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
