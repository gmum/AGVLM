"""Per-block checkpointing for CT-ViT."""

from __future__ import annotations

from types import MethodType
from typing import cast

import torch
from torch.utils.checkpoint import checkpoint

__all__ = ["enable_block_checkpointing"]


def _block(
    peg,
    self_attn,
    feed_forward,
    x: torch.Tensor,
    video_shape,
    attn_bias,
    self_attn_mask,
) -> torch.Tensor:
    if peg is not None:
        x = peg(x, shape=video_shape) + x
    x = self_attn(x, attn_bias=attn_bias, mask=self_attn_mask) + x
    return feed_forward(x) + x


def _checkpointed_forward(
    self,
    x: torch.Tensor,
    video_shape=None,
    attn_bias=None,
    context=None,
    self_attn_mask=None,
    cross_attn_context_mask=None,
):
    for peg, self_attn, _cross_attn, feed_forward in self.layers:
        x = cast(
            torch.Tensor,
            checkpoint(
                _block,
                peg,
                self_attn,
                feed_forward,
                x,
                video_shape,
                attn_bias,
                self_attn_mask,
                use_reentrant=False,
            ),
        )
    return self.norm_out(x)


def enable_block_checkpointing(module: torch.nn.Module) -> None:
    """Install the wrapper on a CT-ViT's two encoder transformers."""
    for name in ("enc_spatial_transformer", "enc_temporal_transformer"):
        transformer = getattr(module, name)
        if getattr(transformer, "_ct_clip_checkpointed", False):
            continue
        transformer.forward = MethodType(_checkpointed_forward, transformer)
        transformer._ct_clip_checkpointed = True
