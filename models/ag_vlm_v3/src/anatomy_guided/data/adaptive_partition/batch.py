"""Partitioning a padded batch, one study at a time."""

from __future__ import annotations

import torch

from .blocks import block_stats, block_stats_from_lattice, stack_stats
from .policy import AIR_HU, SMALL_ORGANS, air_threshold, small_dense_ids, small_lookup
from .tokenize import TokenBatch, adaptive_tokens

__all__ = ["partition_batch", "partition_batch_from_lattice"]


def partition_batch(
    image: torch.Tensor,
    seg: torch.Tensor,
    organ_names: tuple[str, ...] | list[str],
    air_hu: float = AIR_HU,
    small_organs: tuple[str, ...] | None = None,
) -> TokenBatch:
    """Assign every voxel of a padded batch to exactly one token."""
    names = SMALL_ORGANS if small_organs is None else tuple(small_organs)
    is_small = small_lookup(small_dense_ids(organ_names, names), len(organ_names))
    threshold = air_threshold(air_hu)
    stats = stack_stats(
        [
            block_stats(
                image[study : study + 1],
                seg[study : study + 1],
                threshold,
                is_small,
            )
            for study in range(image.shape[0])
        ]
    )
    return adaptive_tokens(stats)


def partition_batch_from_lattice(
    image: torch.Tensor,
    organ_id: torch.Tensor,
    small: torch.Tensor,
    air_hu: float = AIR_HU,
) -> TokenBatch:
    """Partition a padded batch from a predicted organ lattice at the finest tier."""
    threshold = air_threshold(air_hu)
    stats = stack_stats(
        [
            block_stats_from_lattice(
                image[study : study + 1],
                organ_id[study : study + 1],
                small[study : study + 1],
                threshold,
            )
            for study in range(image.shape[0])
        ]
    )
    return adaptive_tokens(stats)
