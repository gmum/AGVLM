"""Lightning modules and the architecture registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import pytorch_lightning as pl

from .anatomy_guided import (
    AnatomyGuidedVLM,
    MaskPrediction,
    build_anatomy_guided_vlm,
)
from .anatomy_guided_drop import (
    AnatomyGuidedDropVLM,
    build_anatomy_guided_drop_vlm,
)
from .loss import SigLIPLoss
from .mask_head import StemMaskHead
from .partition import GroundTruthPartitioner, PredictedPartitioner, label_lattice
from .readout import OrganItem, OrganReadout, intact_organ_mask, token_flags
from .seg_losses import DiceAccumulator, HardDiceAccumulator, SoftDiceLoss
from .stem import ConvStem
from .text import FrozenTextTower
from .token_affinity import TokenOrganHead, pooling_weights
from .vlm import MambaVLM

if TYPE_CHECKING:  # pragma: no cover
    from ..config.schema import ModelConfig, RunConfig, SegDecoderConfig, TrainConfig

__all__ = [
    "ARCHES",
    "BUILDERS",
    "AnatomyGuidedDropVLM",
    "AnatomyGuidedVLM",
    "Builder",
    "ConvStem",
    "DiceAccumulator",
    "FrozenTextTower",
    "GroundTruthPartitioner",
    "HardDiceAccumulator",
    "MambaVLM",
    "MaskPrediction",
    "OrganItem",
    "OrganReadout",
    "PredictedPartitioner",
    "SigLIPLoss",
    "SoftDiceLoss",
    "StemMaskHead",
    "TokenOrganHead",
    "build_anatomy_guided_drop_vlm",
    "build_anatomy_guided_vlm",
    "build_module",
    "intact_organ_mask",
    "label_lattice",
    "pooling_weights",
    "token_flags",
]

Builder = Callable[["ModelConfig", "TrainConfig", "list[str]"], pl.LightningModule]

ARCHES: dict[str, type[pl.LightningModule]] = {
    "anatomy-guided": AnatomyGuidedVLM,
    "anatomy-guided-drop": AnatomyGuidedDropVLM,
}


def _seg_decoder(model_cfg: ModelConfig, arch: str) -> SegDecoderConfig:
    seg_cfg = model_cfg.seg_decoder
    if seg_cfg is None:
        raise ValueError(f"model.arch={arch} requires a model.seg_decoder section")
    return seg_cfg


def _build(model_cfg: ModelConfig, train_cfg: TrainConfig, organ_names: list[str]):
    return build_anatomy_guided_vlm(
        model_cfg,
        train_cfg,
        organ_names,
        _seg_decoder(model_cfg, "anatomy-guided"),
    )


def _build_drop(
    model_cfg: ModelConfig, train_cfg: TrainConfig, organ_names: list[str]
):
    return build_anatomy_guided_drop_vlm(
        model_cfg,
        train_cfg,
        organ_names,
        _seg_decoder(model_cfg, "anatomy-guided-drop"),
    )


BUILDERS: dict[str, Builder] = {
    "anatomy-guided": _build,
    "anatomy-guided-drop": _build_drop,
}


def build_module(run: RunConfig, organ_names: list[str]) -> pl.LightningModule:
    """Build the Lightning module named by ``model.arch``."""
    arch = run.model.arch
    if arch not in BUILDERS:
        raise ValueError(
            f"unknown model.arch={arch!r}; expected one of {sorted(BUILDERS)}"
        )
    return BUILDERS[arch](run.model, run.training, organ_names)
