"""Adapters for the trained fvlm checkpoint."""

from __future__ import annotations

from eval.models.fvlm.arms import FVLM_MODELS, FvlmFull
from eval.models.fvlm.base import FvlmCheckpointAdapter

__all__ = ["FVLM_MODELS", "FvlmCheckpointAdapter", "FvlmFull"]
