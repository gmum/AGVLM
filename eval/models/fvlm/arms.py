"""The trained fvlm checkpoint."""

from __future__ import annotations

from pathlib import Path

from eval.models.fvlm.base import FvlmCheckpointAdapter

__all__ = ["FVLM_MODELS", "FvlmFull"]

TRAIN_CONFIGS = (
    Path(__file__).resolve().parents[3] / "models" / "fvlm" / "configs" / "train"
)


class FvlmFull(FvlmCheckpointAdapter):
    """``fvlm-full``: the full shared-cohort fVLM run."""

    name = "fvlm_full"
    config = TRAIN_CONFIGS / "train.yaml"
    run = "fvlm-full"


FVLM_MODELS: tuple[type[FvlmCheckpointAdapter], ...] = (FvlmFull,)
