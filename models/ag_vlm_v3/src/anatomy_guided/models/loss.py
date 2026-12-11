"""SigLIP loss for organ-level image-text contrastive learning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SigLIPLoss"]


class SigLIPLoss(nn.Module):
    """Sigmoid contrastive loss, independent of batch size."""

    def __init__(
        self, init_logit_scale: float = 10.0, learnable: bool = True
    ) -> None:
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(init_logit_scale).log())
        if not learnable:
            self.logit_scale.requires_grad_(False)
        self.learnable = learnable

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        abnormal_flags: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean loss over the ``N x N`` organ-pair similarity matrix."""
        n = image_features.shape[0]
        if n <= 1:
            return image_features.sum() * 0.0

        logits = image_features @ text_features.T * self.logit_scale.exp()
        labels = self.targets(n, abnormal_flags, image_features.device)

        losses = -(
            labels * F.logsigmoid(logits) + (1.0 - labels) * F.logsigmoid(-logits)
        )
        return losses.mean()

    @staticmethod
    def targets(
        n: int,
        abnormal_flags: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        """``(N, N)`` soft target matrix: diagonal plus both-normal pairs."""
        labels = torch.eye(n, device=device, dtype=torch.float32)
        if abnormal_flags is None:
            return labels

        flags = abnormal_flags.bool().view(-1)
        if flags.numel() != n:
            raise ValueError(
                f"abnormal_flags has {flags.numel()} entries, expected {n}"
            )
        is_normal = ~flags
        both_normal = is_normal.unsqueeze(0) & is_normal.unsqueeze(1)
        return torch.maximum(labels, both_normal.float())

    def extra_repr(self) -> str:
        return (
            f"init_logit_scale={float(self.logit_scale.detach().exp()):.3f}, "
            f"learnable={self.learnable}"
        )
