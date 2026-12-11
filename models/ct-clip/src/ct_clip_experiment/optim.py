"""The paper's optimizer."""

from __future__ import annotations

from collections.abc import Iterable

from torch.optim import Adam, AdamW, Optimizer

__all__ = ["build_optimizer"]


def build_optimizer(
    parameters: Iterable,
    *,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float],
) -> Optimizer:
    params = [p for p in parameters if p.requires_grad]
    if weight_decay == 0:
        return Adam(params, lr=learning_rate, betas=betas)

    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    groups = [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}]
    return AdamW(groups, lr=learning_rate, weight_decay=weight_decay, betas=betas)
