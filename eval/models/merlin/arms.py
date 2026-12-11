"""The trained merlin checkpoints, one adapter class each."""

from __future__ import annotations

from pathlib import Path

from eval.models.merlin.base import MerlinCheckpointAdapter

__all__ = [
    "MERLIN_MODELS",
    "MerlinFull",
]

TRAIN_CONFIGS = (
    Path(__file__).resolve().parents[3] / "models" / "merlin" / "configs" / "train"
)


class MerlinFull(MerlinCheckpointAdapter):
    """``merlin-full``: the paper recipe on Merlin train + CancerVerse."""

    name = "merlin_full"
    config = TRAIN_CONFIGS / "train.yaml"
    run = "merlin-full"


MERLIN_MODELS: tuple[type[MerlinCheckpointAdapter], ...] = (MerlinFull,)
