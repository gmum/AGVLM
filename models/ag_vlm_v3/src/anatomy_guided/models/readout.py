"""Per-organ readout: from token sequences to one embedding per organ."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoder.patch_embed import flatten_tokens
from ..runtime.finite import report_norms, watch

__all__ = [
    "OrganItem",
    "OrganReadout",
    "intact_organ_mask",
    "token_flags",
]

Size3 = tuple[int, int, int]


@dataclass
class OrganItem:
    """One organ's contribution to a batch: its studies, texts and features."""

    organ_id: int
    name: str
    texts: list[str]
    abnormal: torch.Tensor
    image_feat: torch.Tensor | None = None
    text_feat: torch.Tensor | None = None
    studies: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    diseases: torch.Tensor | None = None




def intact_organ_mask(segs: torch.Tensor, num_organs: int) -> torch.Tensor:
    """``(B, O)`` bool: organ present in the crop *and* clear of its faces."""
    device = segs.device
    organ_ids = torch.arange(1, num_organs + 1, device=device)

    faces = torch.zeros(segs.shape, dtype=torch.bool, device=device)
    faces[:, 0] = faces[:, -1] = True
    faces[:, :, 0] = faces[:, :, -1] = True
    faces[:, :, :, 0] = faces[:, :, :, -1] = True

    present = torch.zeros(segs.shape[0], num_organs, dtype=torch.bool, device=device)
    touching = torch.zeros_like(present)
    for organ in range(num_organs):
        mask = segs == organ_ids[organ]
        present[:, organ] = mask.any(dim=(1, 2, 3))
        touching[:, organ] = (mask & faces).any(dim=(1, 2, 3))
    return present & ~touching


def token_flags(
    segs: torch.Tensor,
    patch_size: Size3,
    num_organs: int,
    order: str = "idiomatic",
) -> torch.Tensor:
    """``(B, O, L)`` bool: does organ ``o`` occupy any voxel of token ``k``?"""
    device = segs.device
    kernel = tuple(int(p) for p in patch_size)
    num_tokens = 1
    for extent, patch in zip(segs.shape[1:], kernel, strict=True):
        num_tokens *= extent // patch
    flags = torch.zeros(
        segs.shape[0], num_organs, num_tokens, dtype=torch.bool, device=device
    )
    organ_ids = torch.arange(1, num_organs + 1, device=device)
    for organ in range(num_organs):
        mask = (segs == organ_ids[organ]).unsqueeze(1).float()
        pooled = F.max_pool3d(mask, kernel_size=kernel, stride=kernel)
        flags[:, organ] = flatten_tokens(pooled, order).squeeze(-1) > 0
    return flags




class OrganReadout(nn.Module):
    """One learned query per organ, cross-attending over that organ's tokens."""

    def __init__(
        self,
        num_organs: int,
        hidden_dim: int,
        proj_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_organs = num_organs
        self.query_tokens = nn.Parameter(torch.zeros(num_organs, hidden_dim))
        nn.init.trunc_normal_(self.query_tokens, std=0.02)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.projections = nn.ModuleList(
            [nn.Linear(hidden_dim, proj_dim) for _ in range(num_organs)]
        )

    def _query(
        self, organ_id: int, batch: int, context: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The organ's learned query, plus an optional per-study context vector."""
        query = self.query_tokens[organ_id].view(1, 1, -1).expand(batch, 1, -1)
        if context is not None:
            query = query + context.view(batch, 1, -1)
        return query

    def select(
        self,
        tokens: torch.Tensor,
        flags: torch.Tensor,
        studies: torch.Tensor,
        organ_id: int,
    ) -> torch.Tensor:
        """Sparse readout over ground-truth-mask tokens."""
        rows = []
        for study in studies.tolist():
            mask = flags[study, organ_id]
            keys = tokens[study].unsqueeze(0)
            if bool(mask.any()):
                keys = tokens[study, mask].unsqueeze(0)
            attended, _ = self.attention(self._query(organ_id, 1), keys, keys)
            rows.append(attended[0, 0])
        return self.project(torch.stack(rows), organ_id)

    def weight(
        self,
        tokens: torch.Tensor,
        masks: torch.Tensor,
        studies: torch.Tensor,
        organ_id: int,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dense readout over soft-masked tokens."""
        device = tokens.device
        rows = studies.to(device=device)
        masked = tokens.index_select(0, rows) * masks[rows, organ_id].unsqueeze(-1)
        query_context = (
            None if context is None else context.index_select(0, rows)[:, organ_id]
        )
        attended, _ = self.attention(
            self._query(organ_id, rows.shape[0], query_context), masked, masked
        )
        return self.project(attended.squeeze(1), organ_id)

    def project(self, features: torch.Tensor, organ_id: int) -> torch.Tensor:
        """Per-organ linear, then L2-normalise."""
        projected = self.projections[organ_id](features)
        report_norms("readout projection", projected)
        watch("readout projection", projected)
        return F.normalize(projected, dim=-1)
