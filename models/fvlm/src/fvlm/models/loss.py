"""InfoNCE over an organ's batch, with soft targets and a learned temperature."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ContrastiveLoss"]

TEMP_RANGE = (0.001, 0.5)


def _gather(tensor: torch.Tensor) -> torch.Tensor:
    """All ranks' rows of ``tensor``, this rank's still attached to the graph."""
    if not (dist.is_available() and dist.is_initialized()):
        return tensor

    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor.contiguous())
    gathered[dist.get_rank()] = tensor
    return torch.cat(gathered, dim=0)


class ContrastiveLoss(nn.Module):
    """Symmetric InfoNCE for one organ, over the batch gathered across ranks."""

    def __init__(
        self,
        init_temp: float = 0.07,
        bounds: tuple[float, float] = TEMP_RANGE,
        learnable: bool = True,
    ) -> None:
        super().__init__()
        self.temp = nn.Parameter(torch.tensor(init_temp))
        if not learnable:
            self.temp.requires_grad_(False)
        self.bounds = bounds
        self.learnable = learnable

    @property
    def logit_scale(self) -> float:
        """The reciprocal temperature, for callers that need a single number."""
        return float(1.0 / float(self.temp.detach().clamp(*self.bounds)))

    def clamp_temperature(self) -> None:
        """Bound the temperature in place, once per optimizer step."""
        with torch.no_grad():
            self.temp.clamp_(*self.bounds)

    def targets(
        self,
        normal_flags: torch.Tensor,
        caption_hash: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        """``(N, N)`` row-stochastic positives: the diagonal, plus the pairs upstream calls the same."""
        n = normal_flags.shape[0]
        both_normal = normal_flags.bool().view(-1, 1) & normal_flags.bool().view(1, -1)
        both_normal.fill_diagonal_(False)

        positives = both_normal
        if caption_hash is not None:
            same_caption = caption_hash.view(-1, 1) == caption_hash.view(1, -1)
            same_caption.fill_diagonal_(False)
            positives = both_normal | same_caption

        targets = torch.eye(n, device=device) + positives.float()
        return targets / targets.sum(dim=1, keepdim=True)

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        normal_flags: torch.Tensor,
        valid: torch.Tensor | None = None,
        caption_hash: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """``None`` when nothing is available to contrast, else the scalar loss."""
        if valid is None:
            valid = torch.ones(
                image_features.shape[0],
                dtype=torch.bool,
                device=image_features.device,
            )

        image_all = _gather(image_features)
        text_all = _gather(text_features)
        normal_all = _gather(normal_flags.view(-1, 1).float()).view(-1)
        valid_all = _gather(valid.view(-1, 1).float()).view(-1).bool()
        hash_all = None
        if caption_hash is not None:
            hash_all = _gather(caption_hash.view(-1, 1)).view(-1)

        if int(valid_all.sum()) <= 1:
            return None

        targets = self.targets(normal_all, hash_all, image_features.device)
        if len(torch.unique(targets[valid_all])) == 1:
            return None

        logits = image_all @ text_all.T / self.temp
        loss_i2t = self._direction(self._mask(logits, valid_all), targets, valid_all)
        loss_t2i = self._direction(
            self._mask(logits.T, valid_all), targets, valid_all
        )
        return (loss_i2t + loss_t2i) / 2

    @staticmethod
    def _mask(logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Take invalid columns out of every valid row's softmax denominator."""
        logits = logits.masked_fill(~valid.view(1, -1), float("-inf"))
        return logits.masked_fill(~valid.view(-1, 1), 0.0)

    @staticmethod
    def _direction(
        logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """Mean cross-entropy over the valid rows, ignoring the masked entries."""
        log_probs = F.log_softmax(logits, dim=1)
        weighted = log_probs.masked_fill(~valid.view(1, -1), 0.0) * targets
        return -weighted.sum(dim=1)[valid].mean()

    def extra_repr(self) -> str:
        return (
            f"init_temp={float(self.temp.detach()):.3f}, bounds={self.bounds}, "
            f"learnable={self.learnable}"
        )
