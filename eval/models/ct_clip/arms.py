"""The trained ct-clip checkpoints, one adapter class each."""

from __future__ import annotations

from pathlib import Path

from eval.models.ct_clip.base import CtClipCheckpointAdapter

__all__ = [
    "CT_CLIP_MODELS",
    "CtClipFull",
]

TRAIN_CONFIGS = (
    Path(__file__).resolve().parents[3]
    / "models"
    / "ct-clip"
    / "configs"
    / "train"
)


class CtClipFull(CtClipCheckpointAdapter):
    """``ct-clip-full``: upstream CT-CLIP on the shared stem."""

    name = "ct_clip_full"
    config = TRAIN_CONFIGS / "train.yaml"
    run = "ct-clip-full"


CT_CLIP_MODELS: tuple[type[CtClipCheckpointAdapter], ...] = (CtClipFull,)
