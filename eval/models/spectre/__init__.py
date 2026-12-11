"""Adapters for the trained spectre checkpoint."""

from __future__ import annotations

from eval.models.spectre.arms import SPECTRE_MODELS, SpectreFull
from eval.models.spectre.base import SpectreCheckpointAdapter

__all__ = ["SPECTRE_MODELS", "SpectreCheckpointAdapter", "SpectreFull"]
