"""Which tier a block of voxels keeps, as one vectorised rule."""

from __future__ import annotations

import torch

from shared.data import HU_MAX, HU_MIN

from ...encoder.patch_embed import ADAPTIVE_EDGES

__all__ = [
    "AIR_EDGE",
    "AIR_HU",
    "BIG_EDGE",
    "SMALL_ORGANS",
    "air_threshold",
    "should_split",
    "small_dense_ids",
    "small_lookup",
]

AIR_EDGE = ADAPTIVE_EDGES[-1]
BIG_EDGE = 8
TISSUE_EDGE = 16

AIR_HU = -900.0

SMALL_ORGANS = (
    "Adrenal gland",
    "Gall bladder",
    "Pancreas",
    "Prostate",
)


def air_threshold(air_hu: float = AIR_HU) -> float:
    """``air_hu`` in the scaled ``[0, 1]`` intensities the pipeline hands over."""
    return (air_hu - HU_MIN) / (HU_MAX - HU_MIN)


def small_dense_ids(
    organ_names: tuple[str, ...] | list[str],
    small: tuple[str, ...] = SMALL_ORGANS,
) -> frozenset[int]:
    """The dense ids of the small organs this vocabulary contains."""
    wanted = {name.casefold() for name in small}
    return frozenset(
        dense
        for dense, name in enumerate(organ_names, start=1)
        if name.casefold() in wanted
    )


def small_lookup(
    ids: frozenset[int], n_organs: int, device: torch.device | None = None
) -> torch.Tensor:
    """``(O + 1)`` bool table: is dense organ id ``i`` anatomically small?"""
    table = torch.zeros(n_organs + 1, dtype=torch.bool, device=device)
    for organ_id in ids:
        table[organ_id] = True
    return table


def should_split(
    size: int,
    labelled: torch.Tensor,
    small: torch.Tensor,
    tissue: torch.Tensor,
) -> torch.Tensor:
    """Blocks of edge ``size`` that must halve, from their own content alone."""
    keep = torch.where(
        labelled, torch.where(small, ADAPTIVE_EDGES[0], BIG_EDGE), TISSUE_EDGE
    )
    return size > torch.where(
        labelled, keep, torch.where(tissue, TISSUE_EDGE, AIR_EDGE)
    )
