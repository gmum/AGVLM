"""The trained hlip checkpoints, one adapter class each."""

from __future__ import annotations

from pathlib import Path

from eval.models.hlip.base import HlipCheckpointAdapter

__all__ = [
    "HLIP_MODELS",
    "HlipFull",
]

TRAIN_CONFIGS = (
    Path(__file__).resolve().parents[3] / "models" / "hlip" / "configs" / "train"
)


class HlipFull(HlipCheckpointAdapter):
    """``hlip-full``: the full-data run on the shared cohort."""

    name = "hlip_full"
    config = TRAIN_CONFIGS / "train.yaml"
    run = "hlip-full"


HLIP_MODELS: tuple[type[HlipCheckpointAdapter], ...] = (HlipFull,)
