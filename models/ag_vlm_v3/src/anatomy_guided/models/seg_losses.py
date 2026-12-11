"""Segmentation supervision and metrics, computed one organ channel at a time."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

__all__ = [
    "DiceAccumulator",
    "HardDiceAccumulator",
    "LocalizationStats",
    "SoftDiceLoss",
    "hard_dice_chunk",
    "prob_stats_chunk",
    "soft_bce_chunk",
]

SPATIAL = (1, 2, 3)
"""Reduced dims of a ``(B, C, D, H, W)`` chunk, i.e. everything but the batch."""


class SoftDiceLoss(torch.nn.Module):
    """Soft Dice against dense organ labels, averaged over present pairs."""

    def __init__(
        self,
        smooth: float = 1.0,
        ignore_empty: bool = True,
        chunk_size: int = 4,
    ) -> None:
        super().__init__()
        self.smooth = smooth
        self.ignore_empty = ignore_empty
        self.chunk_size = chunk_size

    def forward_chunk(
        self,
        probs: torch.Tensor,
        targets: torch.Tensor,
        offset: int = 0,
    ) -> tuple[torch.Tensor, int]:
        """Per-pair Dice for one organ chunk."""
        dice_sum: torch.Tensor | None = None
        pairs = 0
        for channel in range(probs.shape[1]):
            dice, present = self._pair_dice(
                probs[:, channel], targets == (offset + channel + 1)
            )
            dice_sum = dice if dice_sum is None else dice_sum + dice
            pairs += present
        if dice_sum is None:
            return probs.sum() * 0.0, 0
        return dice_sum, pairs

    def _pair_dice(
        self, probs: torch.Tensor, target_mask: torch.Tensor
    ) -> tuple[torch.Tensor, int]:
        target_sum = target_mask.sum(dim=SPATIAL, dtype=torch.float32)
        intersection = (probs * target_mask).sum(dim=SPATIAL, dtype=torch.float32)
        cardinality = probs.sum(dim=SPATIAL, dtype=torch.float32) + target_sum
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        if not self.ignore_empty:
            return dice.sum(), int(dice.numel())
        present = target_sum > 0
        return dice[present].sum(), int(present.sum().item())

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Whole-tensor convenience wrapper; equivalent to chunked accumulation."""
        accumulator = DiceAccumulator(self)
        for start in range(0, probs.shape[1], self.chunk_size):
            accumulator.add_chunk(
                probs[:, start : start + self.chunk_size], targets, start
            )
        return accumulator.loss(probs)


@dataclass
class DiceAccumulator:
    """Streams per-chunk Dice sums into one differentiable scalar."""

    loss_fn: SoftDiceLoss
    total: torch.Tensor | None = None
    pairs: int = 0

    def add_chunk(
        self, probs: torch.Tensor, targets: torch.Tensor, offset: int = 0
    ) -> None:
        """Fold one organ chunk into the running sum."""
        chunk_sum, chunk_pairs = self.loss_fn.forward_chunk(probs, targets, offset)
        self.total = chunk_sum if self.total is None else self.total + chunk_sum
        self.pairs += chunk_pairs

    def loss(self, probs: torch.Tensor) -> torch.Tensor:
        """``1 - mean(dice)`` over the pairs seen so far."""
        if self.total is None or self.pairs == 0:
            return probs.sum() * 0.0
        return 1.0 - self.total / float(self.pairs)

    def mean_dice(self) -> torch.Tensor:
        """``mean(dice)``, detached; NaN when no organ was present."""
        if self.total is None or self.pairs == 0:
            return torch.tensor(float("nan"))
        return (self.total / float(self.pairs)).detach()


@dataclass
class HardDiceAccumulator:
    """Streams no-grad hard-Dice sums so the metric threshold stays explicit."""

    thresholds: tuple[float, ...] = (0.5, 0.2, 0.1)
    sums: dict[float, float] = field(default_factory=dict)
    pairs: int = 0

    def __post_init__(self) -> None:
        self.sums = dict.fromkeys(self.thresholds, 0.0)

    def add_chunk(
        self, probs: torch.Tensor, targets: torch.Tensor, offset: int = 0
    ) -> None:
        """Fold one organ chunk into every threshold's running sum."""
        pairs = 0
        for index, threshold in enumerate(self.thresholds):
            chunk_sum, chunk_pairs = hard_dice_chunk(probs, targets, offset, threshold)
            self.sums[threshold] += chunk_sum
            if index == 0:
                pairs = chunk_pairs
        self.pairs += pairs

    def score(self) -> torch.Tensor:
        """Best mean hard Dice over the thresholds; NaN if nothing was present."""
        if self.pairs == 0:
            return torch.tensor(float("nan"))
        best = max(self.sums.values())
        return torch.tensor(best / float(self.pairs))


def soft_bce_chunk(
    probs: torch.Tensor,
    targets: torch.Tensor,
    offset: int = 0,
    ignore_empty: bool = True,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, int]:
    """Mean binary cross-entropy over present ``(study, organ)`` pairs."""
    voxels = probs.shape[2] * probs.shape[3] * probs.shape[4]
    bce_sum: torch.Tensor | None = None
    pairs = 0
    for channel in range(probs.shape[1]):
        p = probs[:, channel].float().clamp(min=eps, max=1.0 - eps)
        target_mask = targets == (offset + channel + 1)
        t = target_mask.to(p.dtype)
        per_pair = -(t * p.log() + (1.0 - t) * torch.log1p(-p)).sum(
            dim=SPATIAL
        ) / float(voxels)
        if ignore_empty:
            present = target_mask.amax(dim=SPATIAL)
            selected = per_pair[present].sum()
            pairs += int(present.sum().item())
        else:
            selected = per_pair.sum()
            pairs += p.shape[0]
        bce_sum = selected if bce_sum is None else bce_sum + selected
    if bce_sum is None:
        return probs.sum() * 0.0, 0
    return bce_sum, pairs


@torch.no_grad()
def hard_dice_chunk(
    probs: torch.Tensor,
    targets: torch.Tensor,
    offset: int = 0,
    threshold: float = 0.5,
) -> tuple[float, int]:
    """No-grad hard Dice at one threshold for one organ chunk."""
    prob_dims = (2, 3, 4)
    predicted = (probs > threshold).float()
    channels = probs.shape[1]
    organ_ids = (
        torch.arange(offset, offset + channels, device=probs.device).view(
            1, channels, 1, 1, 1
        )
        + 1
    )
    truth = (targets.unsqueeze(1) == organ_ids).float()

    intersection = (predicted * truth).sum(dim=prob_dims)
    cardinality = predicted.sum(dim=prob_dims) + truth.sum(dim=prob_dims)
    dice = (2.0 * intersection + 1e-6) / (cardinality + 1e-6)
    present = truth.sum(dim=prob_dims) > 0
    return float(dice[present].sum().item()), int(present.sum().item())


@dataclass
class LocalizationStats:
    """Threshold-free localisation diagnostic."""

    inside_sum: float = 0.0
    inside_voxels: int = 0
    outside_sum: float = 0.0
    outside_voxels: int = 0

    @torch.no_grad()
    def add_chunk(
        self, probs: torch.Tensor, targets: torch.Tensor, offset: int = 0
    ) -> None:
        """Fold one organ chunk into the running sums."""
        for channel in range(probs.shape[1]):
            p = probs[:, channel]
            mask = targets == (offset + channel + 1)
            inside = float((p * mask).sum(dtype=torch.float32))
            self.inside_sum += inside
            self.inside_voxels += int(mask.sum())
            self.outside_sum += float(p.sum(dtype=torch.float32)) - inside
            self.outside_voxels += p.numel() - int(mask.sum())

    def means(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(mean_inside, mean_outside)``; NaN where no voxels were counted."""
        inside = (
            torch.tensor(float("nan"))
            if self.inside_voxels == 0
            else torch.tensor(self.inside_sum / self.inside_voxels)
        )
        outside = (
            torch.tensor(float("nan"))
            if self.outside_voxels == 0
            else torch.tensor(self.outside_sum / self.outside_voxels)
        )
        return inside, outside


def prob_stats_chunk(
    probs: torch.Tensor,
    targets: torch.Tensor,
    offset: int = 0,
) -> tuple[float, int, float, int]:
    """One-shot version of :class:`LocalizationStats` for a single chunk."""
    stats = LocalizationStats()
    stats.add_chunk(probs, targets, offset)
    return (
        stats.inside_sum,
        stats.inside_voxels,
        stats.outside_sum,
        stats.outside_voxels,
    )
