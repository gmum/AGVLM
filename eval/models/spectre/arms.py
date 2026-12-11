"""The trained spectre checkpoint."""

from __future__ import annotations

from pathlib import Path

from eval.models.spectre.base import SpectreCheckpointAdapter

__all__ = ["SPECTRE_MODELS", "SpectreFull"]

TRAIN_CONFIGS = (
    Path(__file__).resolve().parents[3]
    / "models"
    / "spectre"
    / "configs"
    / "train"
)


class SpectreFull(SpectreCheckpointAdapter):
    """``spectre-full``: the full shared-cohort SPECTRE run."""

    name = "spectre_full"
    config = TRAIN_CONFIGS / "train.yaml"
    run = "spectre-full"


SPECTRE_MODELS: tuple[type[SpectreCheckpointAdapter], ...] = (SpectreFull,)
