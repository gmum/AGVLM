"""Token-level organ mask head over the stem feature grid."""

from __future__ import annotations

from collections.abc import Iterator
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..encoder.patch_embed import Size3, as_size3, flatten_tokens, inverse

__all__ = ["StemMaskHead"]


class StemMaskHead(nn.Module):
    """Predict soft organ masks from the stem's grid features."""

    def __init__(
        self,
        channels: int,
        num_organs: int,
        patch_size: Size3,
        hidden: int = 256,
        use_checkpoint: bool = True,
        order: str = "idiomatic",
    ) -> None:
        super().__init__()
        self.patch_size = as_size3(patch_size)
        self.num_organs = int(num_organs)
        self.use_checkpoint = bool(use_checkpoint)
        self.order = order
        self.token_in_proj = nn.Linear(channels, hidden)
        self.token_fuse = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, self.num_organs)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def grid_for(self, size: Size3) -> Size3:
        d, h, w = size
        pd, ph, pw = self.patch_size
        return (d // pd, h // ph, w // pw)

    def _trunk(self, features: torch.Tensor, size: Size3) -> torch.Tensor:
        grid = self.grid_for(size)
        if tuple(features.shape[2:]) != grid:
            raise ValueError(
                f"stem features {tuple(features.shape[2:])} do not match the "
                f"mask-head grid {grid}"
            )
        tokens = flatten_tokens(features, self.order)
        fused = self.token_fuse(F.gelu(self.token_in_proj(tokens)))
        return inverse(fused, grid, self.order)

    def _prob_chunk(
        self,
        trunk_feats: torch.Tensor,
        offset: int,
        width: int,
        size: Size3,
    ) -> torch.Tensor:
        weight = self.head.weight[offset : offset + width]
        bias = self.head.bias
        bias = bias[offset : offset + width] if bias is not None else None
        batch = trunk_feats.shape[0]
        flat = trunk_feats.flatten(start_dim=2).permute(0, 2, 1)
        logits = F.linear(flat, weight, bias).permute(0, 2, 1)
        logits = logits.reshape(batch, width, *trunk_feats.shape[2:])
        logits = F.interpolate(logits, size=size, mode="trilinear", align_corners=False)
        return torch.sigmoid(logits)

    def iter_prob_chunks(
        self,
        features: torch.Tensor,
        size: Size3,
        chunk_size: int = 2,
    ) -> Iterator[torch.Tensor]:
        """Yield ``(B, c, D, H, W)`` soft masks covering all organs."""
        trunk_feats = self._trunk(features, size)
        checkpointing = (
            self.use_checkpoint and self.training and torch.is_grad_enabled()
        )
        for offset in range(0, self.num_organs, chunk_size):
            width = min(chunk_size, self.num_organs - offset)
            if checkpointing:
                yield cast(
                    torch.Tensor,
                    checkpoint(
                        self._prob_chunk,
                        trunk_feats,
                        offset,
                        width,
                        size,
                        use_reentrant=False,
                    ),
                )
            else:
                yield self._prob_chunk(trunk_feats, offset, width, size)
