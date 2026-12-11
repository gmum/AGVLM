"""Upstream's dual CLIP objective, both halves of it."""

from __future__ import annotations

import torch
import torch.distributed as dist
from open_clip.loss import ClipLoss
from torch import nn

__all__ = ["DualClipLoss"]


class DualClipLoss(nn.Module):
    """The sentence half and the report half, averaged."""

    def __init__(self, local_loss: bool = True, gather_with_grad: bool = True) -> None:
        super().__init__()
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Both halves from one pair of towers' output."""
        rank, world_size = self.rank_and_world()
        loss_fn = ClipLoss(
            local_loss=self.local_loss,
            gather_with_grad=self.gather_with_grad,
            rank=rank,
            world_size=world_size,
        )
        batch = image_features.shape[0]
        sentence = loss_fn(
            image_features[:, 0, :],
            text_features[:batch],
            logit_scale=logit_scale,
        )
        report = loss_fn(
            image_features[:, 1, :],
            text_features[batch:],
            logit_scale=logit_bias.exp(),
        )
        return {
            "loss": 0.5 * sentence + 0.5 * report,
            "loss_sentence": sentence,
            "loss_report": report,
        }

    @staticmethod
    def rank_and_world() -> tuple[int, int]:
        """This process's place in the job, or a single-process answer."""
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1
