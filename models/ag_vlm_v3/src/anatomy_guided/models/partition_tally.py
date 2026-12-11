"""Per-epoch token accounting for one partition source."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from ..encoder.patch_embed import ADAPTIVE_EDGES

__all__ = ["PartitionTally"]


@dataclass
class PartitionTally:
    """Running totals over a split's partitions."""

    tiers: list[int] = field(default_factory=lambda: [0] * len(ADAPTIVE_EDGES))
    studies: int = 0
    total: int = 0
    low: int | None = None
    high: int | None = None
    scanned_total: int = 0
    scanned_low: int | None = None
    scanned_high: int | None = None

    def record(self, layout: dict[str, Any], scanned: torch.Tensor | None = None) -> None:
        """Fold one batch's partition sizes into the totals."""
        counts = layout["valid"].sum(dim=1)
        self.studies += int(counts.numel())
        self.total += int(counts.sum().item())
        self.low = min(int(counts.min().item()), self.low or counts.numel())
        self.high = max(int(counts.max().item()), self.high or 0)
        tiers = torch.bincount(
            layout["tier"][layout["valid"]], minlength=len(ADAPTIVE_EDGES)
        )
        for index, count in enumerate(tiers.tolist()):
            self.tiers[index] += int(count)
        if scanned is not None:
            kept = scanned.sum(dim=1)
            self.scanned_total += int(kept.sum().item())
            self.scanned_low = min(
                int(kept.min().item()), self.scanned_low or kept.numel()
            )
            self.scanned_high = max(int(kept.max().item()), self.scanned_high or 0)

    def reset(self) -> None:
        self.tiers = [0] * len(ADAPTIVE_EDGES)
        self.studies = 0
        self.total = 0
        self.low = None
        self.high = None
        self.scanned_total = 0
        self.scanned_low = None
        self.scanned_high = None

    def mean(self) -> float:
        return self.total / self.studies

    def scanned_mean(self) -> float:
        return self.scanned_total / self.studies

    def human_line(self, tag: str) -> str:
        """The human-readable line; empty when nothing was recorded."""
        if self.studies == 0:
            return ""
        histogram = " ".join(
            f"{edge}^3={count}"
            for edge, count in zip(ADAPTIVE_EDGES, self.tiers, strict=True)
        )
        scanned = ""
        if self.scanned_high is not None:
            scanned = (
                f" | scanned/study mean={self.scanned_mean():.1f} "
                f"min={self.scanned_low} max={self.scanned_high}"
            )
        return (
            f"[PARTITION] {tag} tokens/study mean={self.mean():.1f} "
            f"min={self.low} max={self.high} over {self.studies} studies"
            f"{scanned} | {histogram}"
        )

    def machine_line(self, tag: str) -> str:
        """The tab-separated twin a figure script parses."""
        fields = "\t".join(
            f"tier_{edge}={count}"
            for edge, count in zip(ADAPTIVE_EDGES, self.tiers, strict=True)
        )
        scanned = ""
        if self.scanned_high is not None:
            scanned = (
                f"\tscanned_mean={self.scanned_mean():.1f}"
                f"\tscanned_min={self.scanned_low}"
                f"\tscanned_max={self.scanned_high}"
            )
        return (
            f"PARTITION\tsplit={tag}\tstudies={self.studies}"
            f"\tmean={self.mean():.1f}\tmin={self.low}\tmax={self.high}"
            f"{scanned}\t{fields}"
        )
