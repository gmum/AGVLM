"""Adapters for the ag-vlm-v3 checkpoints."""

from __future__ import annotations

from eval.models.ag_vlm_v3.arms import (
    AG_VLM_V3_MODELS,
    AgvlmV3,
    AgvlmV3Noaffinity,
    AgvlmV3Nodrop,
    AgvlmV3Nosmall,
    AgvlmV3Raster,
    AgvlmV3Uniform16,
)
from eval.models.ag_vlm_v3.base import AgVlmV3CheckpointAdapter

__all__ = [
    "AG_VLM_V3_MODELS",
    "AgVlmV3CheckpointAdapter",
    "AgvlmV3",
    "AgvlmV3Noaffinity",
    "AgvlmV3Nodrop",
    "AgvlmV3Nosmall",
    "AgvlmV3Raster",
    "AgvlmV3Uniform16",
]
