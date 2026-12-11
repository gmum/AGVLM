"""Checkpoint adapters for the ag-vlm-v3 run and its ablations."""

from __future__ import annotations

from pathlib import Path

from eval.models.ag_vlm_v3.base import AgVlmV3CheckpointAdapter

__all__ = [
    "AG_VLM_V3_MODELS",
    "AgvlmV3",
    "AgvlmV3Noaffinity",
    "AgvlmV3Nodrop",
    "AgvlmV3Nosmall",
    "AgvlmV3Raster",
    "AgvlmV3Uniform16",
]

V3_CONFIGS = (
    Path(__file__).resolve().parents[3]
    / "models"
    / "ag_vlm_v3"
    / "configs"
    / "train"
)

ABLATION_CONFIGS = (
    Path(__file__).resolve().parents[3]
    / "models"
    / "ag_vlm_v3_ablations"
    / "configs"
    / "train"
)


class AgvlmV3(AgVlmV3CheckpointAdapter):
    """The full anatomy-guided v3 model."""

    name = "agvlm_v3"
    config = V3_CONFIGS / "anatomy-guided-v3.yaml"
    run = "ag-vlm-v3"


class AgvlmV3Nodrop(AgVlmV3CheckpointAdapter):
    """Background-token removal disabled."""

    name = "agvlm_v3_nodrop"
    config = ABLATION_CONFIGS / "anatomy-guided-v3-nodrop.yaml"
    run = "ag-vlm-v3-nodrop"


class AgvlmV3Uniform16(AgVlmV3CheckpointAdapter):
    """One fixed 16^3 token tier instead of adaptive patching."""

    name = "agvlm_v3_uniform16"
    config = ABLATION_CONFIGS / "anatomy-guided-v3-uniform16.yaml"
    run = "ag-vlm-v3-uniform16"


class AgvlmV3Raster(AgVlmV3CheckpointAdapter):
    """Raster scan order instead of anatomical token sorting."""

    name = "agvlm_v3_raster"
    config = ABLATION_CONFIGS / "anatomy-guided-v3-raster.yaml"
    run = "ag-vlm-v3-raster"


class AgvlmV3Noaffinity(AgVlmV3CheckpointAdapter):
    """Token-affinity head removed."""

    name = "agvlm_v3_noaffinity"
    config = ABLATION_CONFIGS / "anatomy-guided-v3-noaffinity.yaml"
    run = "ag-vlm-v3-noaffinity"


class AgvlmV3Nosmall(AgVlmV3CheckpointAdapter):
    """The 4^3 small-organ tier removed."""

    name = "agvlm_v3_nosmall"
    config = ABLATION_CONFIGS / "anatomy-guided-v3-nosmall.yaml"
    run = "ag-vlm-v3-nosmall"


AG_VLM_V3_MODELS: tuple[type[AgVlmV3CheckpointAdapter], ...] = (
    AgvlmV3,
    AgvlmV3Nodrop,
    AgvlmV3Uniform16,
    AgvlmV3Raster,
    AgvlmV3Noaffinity,
    AgvlmV3Nosmall,
)
