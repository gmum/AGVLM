"""Recompute each backbone block instead of storing its activations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

__all__ = ["CheckpointedBackbone"]


class CheckpointedBackbone(nn.Module):
    """A backbone whose block activations are recomputed in the backward pass."""

    backbone: nn.Module

    def __init__(self, backbone: nn.Module, *, enabled: bool = True) -> None:
        super().__init__()
        self.backbone = backbone
        self.enabled = enabled

    def __getattr__(self, name: str) -> Any:
        """Reach the wrapped module's attributes, as if it were not wrapped."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            module = self._modules.get("backbone")
            if module is None:
                raise
            return getattr(module, name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        backbone = self.backbone
        if not self.enabled or not self.training or not torch.is_grad_enabled():
            return cast(torch.Tensor, backbone(x))

        required = (
            "patch_embed",
            "_pos_embed",
            "patch_drop",
            "norm_pre",
            "blocks",
            "norm",
            "forward_head",
        )
        if not all(hasattr(backbone, name) for name in required):
            return cast(torch.Tensor, backbone(x))

        modules = cast(Any, backbone)
        hidden = modules.patch_embed(x)
        hidden, rope = modules._pos_embed(hidden)
        hidden = modules.patch_drop(hidden)
        hidden = modules.norm_pre(hidden)
        block: Callable[..., torch.Tensor]
        for block in modules.blocks:
            hidden = cast(
                torch.Tensor,
                checkpoint(block, hidden, rope=rope, use_reentrant=False),
            )
        hidden = modules.norm(hidden)
        return cast(torch.Tensor, modules.forward_head(hidden))
