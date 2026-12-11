"""The two adaptive partitioners: from the predicted masks and from ground truth."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import torch

from ..config.schema import PartitionConfig
from ..data.adaptive_partition import (
    SMALL_ORGANS,
    adaptive_tokens,
    air_threshold,
    block_stats,
    block_stats_from_lattice,
    small_dense_ids,
    small_lookup,
    stack_stats,
    uniform_keeps,
)

__all__ = [
    "GroundTruthPartitioner",
    "PredictedPartitioner",
    "label_lattice",
    "model_layout",
]


def label_lattice(
    probability: torch.Tensor,
    threshold: float,
    is_small: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(B, K, D/4, H/4, W/4)`` probabilities -> dense id and small lattices."""
    present = probability > threshold
    organs = torch.arange(1, probability.shape[1] + 1, device=probability.device)
    candidate = torch.where(
        present,
        organs.view(1, -1, 1, 1, 1),
        torch.full_like(probability, probability.shape[1] + 1, dtype=torch.long),
    ).amin(dim=1)
    organ_id = torch.where(
        candidate > probability.shape[1],
        torch.zeros_like(candidate),
        candidate,
    )
    small = (present & is_small[1:].view(1, -1, 1, 1, 1)).any(dim=1)
    return organ_id, small


def model_layout(
    stats: Any, device: torch.device, uniform_edge: int | None = None
) -> dict[str, Any]:
    """One batch's :class:`~anatomy_guided.data.adaptive_partition.blocks.BlockStats` as the ``token_layout`` dict the trunk consumes."""
    host = replace(
        stats,
        organ_id=tuple(t.cpu() for t in stats.organ_id),
        tissue=tuple(t.cpu() for t in stats.tissue),
        small=tuple(t.cpu() for t in stats.small),
        mean=tuple(t.cpu() for t in stats.mean),
    )
    keeps = None if uniform_edge is None else uniform_keeps(host, uniform_edge)
    tokens = adaptive_tokens(host, keeps=keeps)
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in tokens.as_layout().items()
    }


class PredictedPartitioner:
    """Build ``token_layout`` from a predicted organ lattice."""

    def __init__(
        self,
        organ_names: Sequence[str],
        cfg: PartitionConfig | None = None,
    ) -> None:
        self.cfg = cfg or PartitionConfig()
        self.organ_names = list(organ_names)
        names = SMALL_ORGANS if self.cfg.small_organs is None else self.cfg.small_organs
        ids = small_dense_ids(self.organ_names, names)
        self._is_small = small_lookup(ids, len(self.organ_names))

    def __call__(
        self, image: torch.Tensor, probability: torch.Tensor
    ) -> dict[str, Any]:
        organ_id, small = label_lattice(
            probability.detach(),
            self.cfg.mask_threshold,
            self._is_small.to(probability.device),
        )
        threshold = air_threshold(self.cfg.air_hu)
        stats = stack_stats(
            [
                block_stats_from_lattice(
                    image[index : index + 1].detach(),
                    organ_id[index : index + 1],
                    small[index : index + 1],
                    threshold,
                )
                for index in range(image.shape[0])
            ]
        )
        return model_layout(stats, image.device, self.cfg.uniform_edge)


class GroundTruthPartitioner:
    """Build ``token_layout`` from the batch's dense ground-truth labels."""

    def __init__(
        self,
        organ_names: Sequence[str],
        cfg: PartitionConfig | None = None,
    ) -> None:
        self.cfg = cfg or PartitionConfig()
        self.organ_names = tuple(organ_names)
        names = SMALL_ORGANS if self.cfg.small_organs is None else self.cfg.small_organs
        ids = small_dense_ids(self.organ_names, names)
        self._is_small = small_lookup(ids, len(self.organ_names))

    def __call__(self, image: torch.Tensor, seg: torch.Tensor) -> dict[str, Any]:
        threshold = air_threshold(self.cfg.air_hu)
        stats = stack_stats(
            [
                block_stats(
                    image[index : index + 1].detach(),
                    seg[index : index + 1].detach(),
                    threshold,
                    self._is_small,
                )
                for index in range(image.shape[0])
            ]
        )
        return model_layout(stats, image.device, self.cfg.uniform_edge)
