"""One embedding per organ, read out of the tokens its mask covers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config.schema import READOUT_HEADS

__all__ = ["OrganReadout"]


class OrganReadout(nn.Module):
    """Per-organ attention pooling over ground-truth-mask tokens."""

    def __init__(
        self,
        num_organs: int,
        hidden_dim: int,
        proj_dim: int,
        num_heads: int = READOUT_HEADS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_organs = num_organs
        self.hidden_dim = hidden_dim
        self.proj_dim = proj_dim

        self.query_tokens = nn.Parameter(
            torch.zeros(num_organs, hidden_dim)
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.projections = nn.ModuleList(
            nn.Linear(hidden_dim, proj_dim) for _ in range(num_organs)
        )

    def select(
        self,
        levels: list[torch.Tensor],
        flags: torch.Tensor,
        studies: torch.Tensor,
        organ_id: int,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed one organ for every study of the batch, whole or not."""
        device = self.query_tokens.device
        dtype = self.projections[organ_id].weight.dtype
        valid = torch.zeros(batch_size, dtype=torch.bool, device=device)
        if studies.numel() == 0:
            return (
                torch.zeros(batch_size, self.proj_dim, device=device, dtype=dtype),
                valid,
            )

        query = self.query_tokens[organ_id].view(1, 1, self.hidden_dim)
        rows = []
        for study, tokens in zip(
            studies.tolist(), flags[studies, organ_id], strict=True
        ):
            keys = torch.cat(
                [level[study, tokens] for level in levels], dim=0
            ).unsqueeze(0)
            attended, _ = self.attention(query, keys, keys)
            rows.append(attended[0, 0])
        features = torch.zeros(batch_size, self.proj_dim, device=device, dtype=dtype)
        features[studies] = self.project(torch.stack(rows), organ_id).to(dtype)
        valid[studies] = True
        return features, valid

    def project(self, features: torch.Tensor, organ_id: int) -> torch.Tensor:
        """This organ's own linear map, then L2 normalisation."""
        return F.normalize(self.projections[organ_id](features), dim=-1)
