"""Tiered patch embedding over a variable-size token partition."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .patch_embed import (
    ADAPTIVE_EDGES,
    Size3,
    as_size3,
    check_layout,
    check_order,
)
from .stem_features import sample_token_features
from .tier_means import TierMeans

__all__ = ["AdaptivePatchEmbedding3D"]


class AdaptivePatchEmbedding3D(nn.Module):
    """One token embedding per adaptive block, from its mean and the stem grid."""

    def __init__(
        self,
        in_channels: int = 1,
        embed_dim: int = 192,
        edges: tuple[int, ...] = ADAPTIVE_EDGES,
        order: str = "idiomatic",
        feature_channels: int = 0,
    ) -> None:
        super().__init__()
        if tuple(edges) != ADAPTIVE_EDGES:
            raise ValueError(
                f"the partition emits edges {list(ADAPTIVE_EDGES)}, got {list(edges)}"
            )
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.edges = tuple(int(e) for e in edges)
        self.order = check_order(order)
        self.feature_channels = int(feature_channels)
        if self.feature_channels < 0:
            raise ValueError(
                f"feature_channels={self.feature_channels} must be >= 0"
            )
        self.means = TierMeans(self.in_channels, self.edges)
        self.tier_embed = nn.Embedding(len(self.edges), self.embed_dim)
        nn.init.trunc_normal_(self.tier_embed.weight, std=0.02)
        self.pad_token = nn.Parameter(torch.zeros(self.embed_dim))
        nn.init.trunc_normal_(self.pad_token, std=0.02)
        self.proj = nn.Linear(
            len(self.edges) * self.in_channels
            + len(self.edges)
            + self.feature_channels,
            self.embed_dim,
        )

    def forward(
        self,
        x: torch.Tensor,
        token_layout: dict[str, Any] | None = None,
        features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Size3]:
        """``(B, C, D, H, W) -> ((B, L, embed_dim), grid)``."""
        if token_layout is None:
            raise ValueError(
                "AdaptivePatchEmbedding3D needs a token_layout: the token count "
                "is decided by the partition, not by the volume shape"
            )
        layout = check_layout(token_layout)
        valid = layout["valid"]

        pooled = self.means(x)
        routed = self.means.route(pooled, layout["slot"], layout["tier"])
        if self.feature_channels:
            if features is None:
                raise ValueError(
                    "the embedding reads the stem grid, so forward needs "
                    f"features ({self.feature_channels} channels, got None)"
                )
            reads = sample_token_features(
                features,
                layout["center"].to(device=x.device, dtype=x.dtype),
                layout["extent"].to(device=x.device, dtype=x.dtype),
            )
            read = reads.to(routed.dtype)
            routed = torch.cat((routed, read), dim=-1)
        tokens = self.proj(routed) + self.tier_embed(layout["tier"]).to(
            routed.dtype
        )
        tokens = torch.where(
            valid.unsqueeze(-1), tokens, self.pad_token.to(tokens.dtype)
        )
        return tokens, as_size3(pooled[0].shape[2:])

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, embed_dim={self.embed_dim}, "
            f"edges={list(self.edges)}, feature_channels={self.feature_channels}"
        )
