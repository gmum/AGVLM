"""The mean pyramid an adaptive token reads, and the lookup of its own cell."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["TierMeans"]


class TierMeans(nn.Module):
    """Block means at every tier, and which of them a given token takes."""

    def __init__(self, in_channels: int, edges: tuple[int, ...]) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.edges = tuple(int(e) for e in edges)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The mean pyramid, one lattice per tier, finest first."""
        out = [F.avg_pool3d(x, kernel_size=self.edges[0], stride=self.edges[0])]
        for _ in self.edges[1:]:
            out.append(F.avg_pool3d(out[-1], kernel_size=2, stride=2))
        return out

    def route(
        self,
        pooled: list[torch.Tensor],
        slot: torch.Tensor,
        tier: torch.Tensor,
    ) -> torch.Tensor:
        """``(B, L, tiers * in_channels + tiers)``: each token's mean and its tier."""
        batch, rows = slot.shape
        lanes = len(self.edges) * self.in_channels
        routes = [
            (tier == index).to(pooled[0].dtype).unsqueeze(-1)
            for index in range(len(self.edges))
        ]

        routed = pooled[0].new_zeros(batch, rows, lanes + len(self.edges))
        for index, mean in enumerate(pooled):
            cells = slot.clamp(max=self.lattice_size(mean, batch) - 1)
            flat = mean.permute(0, 1, 4, 3, 2).reshape(batch, self.in_channels, -1)
            gathered = flat.gather(
                2, cells.unsqueeze(1).expand(-1, self.in_channels, -1)
            )
            start = index * self.in_channels
            routed[..., start : start + self.in_channels] += (
                gathered.transpose(1, 2) * routes[index]
            )
        for index, route in enumerate(routes):
            routed[..., lanes + index] = route.squeeze(-1)
        return routed

    def lattice_size(self, mean: torch.Tensor, batch: int) -> int:
        """Cells in one study's ``mean`` lattice, which ``slot`` indexes into."""
        return mean.numel() // batch // self.in_channels
