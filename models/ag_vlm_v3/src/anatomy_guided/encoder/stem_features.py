"""Reading the stem's feature grid at each adaptive token's block centre."""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["sample_token_features"]


def sample_token_features(
    features: torch.Tensor,
    center: torch.Tensor,
    extent: torch.Tensor,
) -> torch.Tensor:
    """``(B, S, D', H', W'), (B, L, 3), (3,) -> (B, L, S)``."""
    batch, rows = center.shape[:2]
    sample = 2.0 * center / extent - 1.0
    reads = F.grid_sample(
        features,
        sample.flip(-1).to(features.dtype).reshape(batch, rows, 1, 1, 3),
        mode="bilinear",
        align_corners=False,
        padding_mode="zeros",
    )
    return reads.squeeze(-1).squeeze(-1).transpose(1, 2)
