"""Upstream's AdamW parameter split."""

from __future__ import annotations

from torch import nn
from torch.optim import AdamW

__all__ = ["build_adamw"]


def _excluded(name: str, param: nn.Parameter) -> bool:
    return (
        param.ndim < 2
        or "bn" in name
        or "ln" in name
        or "bias" in name
        or "logit_scale" in name
    )


def build_adamw(
    module: nn.Module,
    *,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
) -> AdamW:
    """AdamW over the trainable parameters, with upstream's no-decay group."""
    decayed: list[nn.Parameter] = []
    undecayed: list[nn.Parameter] = []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        (undecayed if _excluded(name, param) else decayed).append(param)
    return AdamW(
        [
            {"params": undecayed, "weight_decay": 0.0},
            {"params": decayed, "weight_decay": weight_decay},
        ],
        lr=learning_rate,
        betas=betas,
        eps=eps,
    )
