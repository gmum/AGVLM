"""Turning the block statistics into a flat token list per study."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ...encoder.patch_embed import ADAPTIVE_EDGES, Size3
from .blocks import BlockStats
from .policy import should_split

__all__ = ["TokenBatch", "adaptive_tokens", "keep_masks", "uniform_keeps"]


@dataclass(frozen=True)
class TokenBatch:
    """One batch's token partition, as the layout the trunk consumes."""

    tier: torch.Tensor
    slot: torch.Tensor
    center: torch.Tensor
    organ: torch.Tensor
    valid: torch.Tensor
    grid: tuple[Size3, ...]
    extent: Size3

    @property
    def num_tokens(self) -> int:
        return int(self.tier.shape[1])

    def as_layout(self) -> dict[str, Any]:
        """The ``token_layout`` dict a batch carries."""
        return {
            "tier": self.tier,
            "slot": self.slot,
            "center": self.center,
            "organ": self.organ,
            "valid": self.valid,
            "grid": [list(cells) for cells in self.grid],
            "extent": torch.tensor(self.extent, dtype=torch.float32),
        }

    def histogram(self) -> dict[int, int]:
        """How many rows each edge holds, over the valid ones."""
        tiers = self.tier[self.valid].tolist()
        return {edge: tiers.count(tier) for tier, edge in enumerate(ADAPTIVE_EDGES)}


def keep_masks(
    stats: BlockStats, splits: tuple[torch.Tensor, ...] | None = None
) -> tuple[torch.Tensor, ...]:
    """Per tier, the blocks that are leaves, resolved coarse to fine."""
    coarsest = stats.grids[-1]
    reached = torch.ones(coarsest, dtype=torch.bool, device=stats.organ_id[-1].device)
    keeps: list[torch.Tensor] = []
    for tier in range(len(ADAPTIVE_EDGES) - 1, -1, -1):
        tier_splits = (
            should_split(
                ADAPTIVE_EDGES[tier],
                stats.organ_id[tier] > 0,
                stats.small[tier],
                stats.tissue[tier],
            )
            if splits is None
            else splits[tier]
        )
        alive = reached & tier_splits
        keeps.append(reached if tier == 0 else reached & ~alive)
        reached = alive.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
        reached = reached.repeat_interleave(2, dim=3)
    keeps.reverse()
    return tuple(keeps)


def uniform_keeps(stats: BlockStats, edge: int) -> tuple[torch.Tensor, ...]:
    """Leaf masks for one fixed tier, in place of the adaptive policy."""
    splits = tuple(
        torch.full_like(stats.tissue[tier], ADAPTIVE_EDGES[tier] > edge)
        for tier in range(len(ADAPTIVE_EDGES))
    )
    return keep_masks(stats, splits)


def _study_tokens(
    keeps: tuple[torch.Tensor, ...],
    organ_ids: tuple[np.ndarray, ...],
    grids: tuple[Size3, ...],
    extent: Size3,
    study: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One study's tokens, in raster order of their block start."""
    tiers: list[np.ndarray] = []
    slots: list[np.ndarray] = []
    centres: list[np.ndarray] = []
    organs: list[np.ndarray] = []
    keys: list[np.ndarray] = []
    depth, height, _ = extent

    for tier, edge in enumerate(ADAPTIVE_EDGES):
        cells = np.argwhere(keeps[tier][study].numpy())
        if not cells.size:
            continue
        starts = cells * edge
        gd, gh, _ = grids[tier]
        tiers.append(np.full(cells.shape[0], tier, dtype=np.int64))
        slots.append(
            (cells[:, 2] * (gd * gh) + cells[:, 1] * gd + cells[:, 0]).astype(np.int64)
        )
        centres.append((starts + edge / 2).astype(np.float32))
        organs.append(
            organ_ids[tier][study][cells[:, 0], cells[:, 1], cells[:, 2]].astype(
                np.int64
            )
        )
        keys.append((starts[:, 2] * height + starts[:, 1]) * depth + starts[:, 0])

    if not tiers:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros((0, 3), dtype=np.float32)
        return empty_i, empty_i, empty_f, empty_i

    order = np.argsort(np.concatenate(keys), kind="stable")
    return (
        np.concatenate(tiers)[order],
        np.concatenate(slots)[order],
        np.concatenate(centres)[order],
        np.concatenate(organs)[order],
    )


def adaptive_tokens(
    stats: BlockStats,
    keeps: tuple[torch.Tensor, ...] | None = None,
) -> TokenBatch:
    """Assign every voxel of a padded batch to exactly one token."""
    if keeps is None:
        keeps = keep_masks(stats)
    grids = stats.grids
    lattices = tuple(tensor.to(torch.int32).numpy() for tensor in stats.organ_id)

    studies = [
        _study_tokens(keeps, lattices, grids, stats.extent, study)
        for study in range(stats.organ_id[0].shape[0])
    ]

    batch = stats.organ_id[0].shape[0]
    rows = max(max(len(item[0]) for item in studies), 1)
    tier = torch.zeros(batch, rows, dtype=torch.long)
    slot = torch.zeros(batch, rows, dtype=torch.long)
    center = torch.zeros(batch, rows, 3, dtype=torch.float32)
    organ = torch.zeros(batch, rows, dtype=torch.long)
    valid = torch.zeros(batch, rows, dtype=torch.bool)

    for study, (tiers, slots, centres, study_organs) in enumerate(studies):
        kept = len(tiers)
        if not kept:
            continue
        tier[study, :kept] = torch.from_numpy(tiers)
        slot[study, :kept] = torch.from_numpy(slots)
        center[study, :kept] = torch.from_numpy(centres)
        organ[study, :kept] = torch.from_numpy(study_organs)
        valid[study, :kept] = True

    return TokenBatch(
        tier=tier,
        slot=slot,
        center=center,
        organ=organ,
        valid=valid,
        grid=grids,
        extent=stats.extent,
    )
