"""Adapters for the trained hlip checkpoints."""

from __future__ import annotations

from eval.models.hlip.arms import HLIP_MODELS, HlipFull
from eval.models.hlip.base import HlipCheckpointAdapter

__all__ = [
    "HLIP_MODELS",
    "HlipFull",
    "HlipCheckpointAdapter",
]
