"""Symmetric InfoNCE over the batch, gathered across ranks."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["InfoNCELoss", "gather_features"]


def gather_features(tensor: torch.Tensor) -> torch.Tensor:
    """All ranks' rows of ``tensor``, this rank's still attached to the graph."""
    if not (dist.is_available() and dist.is_initialized()):
        return tensor

    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor.contiguous())
    gathered[dist.get_rank()] = tensor
    return torch.cat(gathered, dim=0)


class InfoNCELoss(nn.Module):
    """Symmetric cross-entropy over cosine similarities scaled by ``logit_scale``."""

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        logit_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Args are already L2-normalised; ``logit_scale`` is the raw parameter."""
        image_all = gather_features(image_features)
        text_all = gather_features(text_features)
        logits = logit_scale.exp() * image_all @ text_all.T
        labels = torch.arange(logits.shape[0], device=logits.device)
        return 0.5 * (
            F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
        )
