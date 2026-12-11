"""Adapters for the trained ct-clip checkpoints."""

from __future__ import annotations

from eval.models.ct_clip.arms import CT_CLIP_MODELS, CtClipFull
from eval.models.ct_clip.base import CtClipCheckpointAdapter

__all__ = [
    "CT_CLIP_MODELS",
    "CtClipFull",
    "CtClipCheckpointAdapter",
]
