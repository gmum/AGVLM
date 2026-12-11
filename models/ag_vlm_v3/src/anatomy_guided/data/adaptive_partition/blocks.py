"""Per-block content of a volume, computed once for every tier at once."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F

from ...encoder.patch_embed import ADAPTIVE_EDGES, Size3, as_size3

__all__ = [
    "NO_ORGAN",
    "BlockStats",
    "block_stats",
    "block_stats_from_lattice",
    "min_pool3d",
    "stack_stats",
]

NO_ORGAN = 255.0


def min_pool3d(x: torch.Tensor, kernel: int, stride: int) -> torch.Tensor:
    """``-max_pool3d(-x)``: torch has no min pool, and negating is exact."""
    return -F.max_pool3d(-x, kernel_size=kernel, stride=stride)


@dataclass(frozen=True)
class BlockStats:
    """The four tiers of block statistics, index 0 the ``4^3`` lattice."""

    extent: Size3

    organ_id: tuple[torch.Tensor, ...]

    tissue: tuple[torch.Tensor, ...]

    small: tuple[torch.Tensor, ...]

    mean: tuple[torch.Tensor, ...]

    @property
    def grids(self) -> tuple[Size3, ...]:
        """Cell counts per tier, aligned with :data:`ADAPTIVE_EDGES`."""
        return tuple(
            as_size3(tuple(int(v) for v in tensor.shape[1:4]))
            for tensor in self.organ_id
        )


def _fine_tier(
    image: torch.Tensor,
    seg: torch.Tensor,
    air_threshold: float,
    is_small: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The ``4^3`` tier as ``(mean, organ_id, tissue, small)``, off the volume."""
    labels = seg.to(torch.float32).unsqueeze(1)

    labelled = torch.where(labels > 0, labels, NO_ORGAN)
    above_air = (image > air_threshold).any(dim=1, keepdim=True).to(torch.float32)
    table = is_small.to(device=image.device, dtype=torch.float32)
    ids = seg.to(dtype=torch.int32, copy=True).clamp_(min=0, max=table.numel() - 1)

    edge = ADAPTIVE_EDGES[0]
    return (
        F.avg_pool3d(image, kernel_size=edge, stride=edge),
        min_pool3d(labelled, edge, edge).squeeze(1),
        F.max_pool3d(above_air, edge, edge).squeeze(1),
        F.max_pool3d(table[ids], edge, edge).squeeze(1),
    )


def block_stats(
    image: torch.Tensor,
    seg: torch.Tensor,
    air_threshold: float,
    is_small: torch.Tensor,
) -> BlockStats:
    """Reduce ``image`` and ``seg`` onto every tier's block lattice."""
    extent = cast(Size3, tuple(int(v) for v in image.shape[2:5]))
    if any(v % ADAPTIVE_EDGES[-1] for v in extent):
        raise ValueError(
            f"volume {extent} is not padded to a multiple of "
            f"{ADAPTIVE_EDGES[-1]}, so it cannot be partitioned"
        )

    fine = _fine_tier(image, seg, air_threshold, is_small)
    mean: list[torch.Tensor] = [fine[0]]
    organ_id: list[torch.Tensor] = [fine[1]]
    tissue: list[torch.Tensor] = [fine[2]]
    small: list[torch.Tensor] = [fine[3]]

    for _tier in range(1, len(ADAPTIVE_EDGES)):
        mean.append(F.avg_pool3d(mean[-1], kernel_size=2, stride=2))
        organ_id.append(min_pool3d(organ_id[-1], 2, 2))
        tissue.append(F.max_pool3d(tissue[-1], 2, 2))
        small.append(F.max_pool3d(small[-1], 2, 2))

    return BlockStats(
        extent=extent,
        organ_id=tuple(
            torch.where(lattice == NO_ORGAN, 0.0, lattice) for lattice in organ_id
        ),
        tissue=tuple(lattice > 0 for lattice in tissue),
        small=tuple(lattice > 0 for lattice in small),
        mean=tuple(mean),
    )


def block_stats_from_lattice(
    image: torch.Tensor,
    organ_id: torch.Tensor,
    small: torch.Tensor,
    air_threshold: float,
) -> BlockStats:
    """Block statistics from an organ lattice at the finest tier."""
    extent = cast(Size3, tuple(int(v) for v in image.shape[2:5]))
    edge = ADAPTIVE_EDGES[0]
    if any(v % ADAPTIVE_EDGES[-1] for v in extent):
        raise ValueError(
            f"volume {extent} is not padded to a multiple of "
            f"{ADAPTIVE_EDGES[-1]}, so it cannot be partitioned"
        )
    cells = tuple(v // edge for v in extent)
    expected = (image.shape[0], *cells)
    if tuple(organ_id.shape) != expected:
        raise ValueError(
            f"organ lattice {tuple(organ_id.shape)} does not match the volume's "
            f"finest tier {expected}"
        )
    if tuple(small.shape) != expected:
        raise ValueError(
            f"small lattice {tuple(small.shape)} does not match {expected}"
        )

    labelled = torch.where(organ_id > 0, organ_id.to(torch.float32), NO_ORGAN)
    above_air = (image > air_threshold).any(dim=1, keepdim=True).to(torch.float32)
    mean: list[torch.Tensor] = [F.avg_pool3d(image, kernel_size=edge, stride=edge)]
    organ: list[torch.Tensor] = [labelled]
    tissue: list[torch.Tensor] = [
        F.max_pool3d(above_air, kernel_size=edge, stride=edge).squeeze(1)
    ]
    small_lattice: list[torch.Tensor] = [small.to(torch.float32)]

    for _tier in range(1, len(ADAPTIVE_EDGES)):
        mean.append(F.avg_pool3d(mean[-1], kernel_size=2, stride=2))
        organ.append(min_pool3d(organ[-1], 2, 2))
        tissue.append(F.max_pool3d(tissue[-1], 2, 2))
        small_lattice.append(F.max_pool3d(small_lattice[-1], 2, 2))

    return BlockStats(
        extent=extent,
        organ_id=tuple(
            torch.where(lattice == NO_ORGAN, 0.0, lattice) for lattice in organ
        ),
        tissue=tuple(lattice > 0 for lattice in tissue),
        small=tuple(lattice > 0 for lattice in small_lattice),
        mean=tuple(mean),
    )


def _concat(per_study: Sequence[BlockStats], field: str) -> tuple[torch.Tensor, ...]:
    """Join one field's per-tier lattices along the batch axis."""
    return tuple(
        torch.cat(lattices, dim=0)
        for lattices in zip(
            *(getattr(stats, field) for stats in per_study), strict=True
        )
    )


def stack_stats(per_study: Sequence[BlockStats]) -> BlockStats:
    """Join per-study statistics into a batch."""
    if not per_study:
        raise ValueError("cannot stack an empty sequence of BlockStats")
    extent = per_study[0].extent
    if any(stats.extent != extent for stats in per_study):
        raise ValueError(
            "cannot stack studies padded to different extents: "
            f"{[stats.extent for stats in per_study]}"
        )
    return BlockStats(
        extent=extent,
        organ_id=_concat(per_study, "organ_id"),
        tissue=_concat(per_study, "tissue"),
        small=_concat(per_study, "small"),
        mean=_concat(per_study, "mean"),
    )
