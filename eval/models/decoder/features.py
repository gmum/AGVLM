"""Shared stem + token bundle for decoder evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from eval.contracts.model import TokenFeatures

__all__ = ["DecoderFeatures"]


@dataclass
class DecoderFeatures:
    """One forward's stem grid and trunk tokens (gradients enabled)."""

    stem: torch.Tensor
    tokens: TokenFeatures
