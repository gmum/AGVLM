"""The maskless readout's second weight: a per-token organ affinity."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..runtime.finite import report_stats, watch

__all__ = ["TokenOrganHead", "pooling_weights"]


class TokenOrganHead(nn.Module):
    """``(B, L, C) -> (B, K, L)`` sigmoid organ affinity per token."""

    def __init__(self, embed_dim: int, num_organs: int, hidden: int = 128) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_organs),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        logits = self.proj(tokens)
        report_stats("affinity logits", logits)
        watch("affinity logits", logits)
        return torch.sigmoid(logits).transpose(1, 2)


def pooling_weights(masks: torch.Tensor, affinity: torch.Tensor) -> torch.Tensor:
    """``(B, K, L)`` stem mask times ``(B, K, L)`` token affinity."""
    return masks * affinity
