"""``AdaptivePatchEncoder``: the v3 trunk over a variable-size token partition."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .adaptive_embed import AdaptivePatchEmbedding3D
from .mamba3d import Mamba3DEncoder
from .patch_embed import ADAPTIVE_EDGES, Size3, inverse

__all__ = ["AdaptivePatchEncoder"]


class AdaptivePatchEncoder(Mamba3DEncoder):
    """``Mamba3DEncoder`` whose tokens are the adaptive patch partition."""

    def __init__(self, *args: Any, feature_channels: int = 0, **kwargs: Any) -> None:
        self.feature_channels = int(feature_channels)
        super().__init__(*args, **kwargs)

    def build_patch_embed(self) -> AdaptivePatchEmbedding3D:
        return AdaptivePatchEmbedding3D(
            in_channels=self.in_channels,
            embed_dim=self.embed_dim,
            order=self.order,
            feature_channels=self.feature_channels,
        )

    def add_pos_embed(
        self,
        x: torch.Tensor,
        grid: Size3,
        token_layout: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Add the table at each token's block centre."""
        if token_layout is None:
            raise ValueError(
                "AdaptivePatchEncoder needs a token_layout to place its tokens"
            )
        extent = token_layout["extent"].to(device=x.device, dtype=x.dtype)
        centre = token_layout["center"] / extent
        sample = 2.0 * centre.flip(-1) - 1.0
        reference = inverse(self.pos_embed, self.grid_size, self.order).to(x.dtype)
        reference = reference.expand(x.shape[0], -1, -1, -1, -1)
        pos = F.grid_sample(
            reference,
            sample[:, :, None, None, :],
            mode="bilinear",
            align_corners=False,
            padding_mode="zeros",
        )
        return x + pos.squeeze(-1).squeeze(-1).transpose(1, 2)

    def report_once(
        self,
        tokens: torch.Tensor,
        grid: Size3,
        token_layout: dict[str, Any] | None = None,
    ) -> None:
        """Print the tier breakdown, then the checkpointing path, once each."""
        if not getattr(self, "_reported_adaptive", False):
            self._reported_adaptive = True
            tier = token_layout["tier"][token_layout["valid"]]
            counts = [
                int((tier == index).sum()) for index in range(len(ADAPTIVE_EDGES))
            ]
            print(
                "[ADAPTIVE] tokens "
                + " ".join(
                    f"{edge}^3={count}"
                    for edge, count in zip(ADAPTIVE_EDGES, counts, strict=True)
                )
                + f" | {tokens.shape[1]} rows/study "
                f"({int(token_layout['valid'].sum())} valid)",
                flush=True,
            )
        super().report_once(tokens, grid, token_layout)
