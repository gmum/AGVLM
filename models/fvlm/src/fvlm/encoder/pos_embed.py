"""A position embedding that can follow the crop."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from lavis.models.blip_models.patchembedding import PatchEmbeddingBlock

__all__ = ["GridPatchEmbedding"]

Size3 = tuple[int, int, int]


class GridPatchEmbedding(PatchEmbeddingBlock):
    """``PatchEmbeddingBlock`` that knows which grid its embeddings belong to."""

    def __init__(self, *args: Any, grid: Size3, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.grid: Size3 = tuple(int(extent) for extent in grid)  # type: ignore[assignment]
        expected = self.grid[0] * self.grid[1] * self.grid[2]
        if expected != self.n_patches:
            raise ValueError(
                f"grid {self.grid} implies {expected} patches, but the parent "
                f"allocated {self.n_patches}"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embeddings(x)
        dim, nd, nh, nw = x.shape[1:]
        if self.proj_type == "conv":
            x = x.flatten(2).transpose(-1, -2)

        pos_embed = self.position_embeddings.view(1, dim, *self.grid)
        if (nd, nh, nw) != self.grid:
            pos_embed = F.interpolate(
                pos_embed,
                size=(nd, nh, nw),
                mode="trilinear",
                align_corners=False,
            )
        embeddings = x + pos_embed.flatten(2).transpose(1, 2)
        return self.dropout(embeddings)
