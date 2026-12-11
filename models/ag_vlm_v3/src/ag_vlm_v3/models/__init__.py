"""Model assembly for ag-vlm-v3."""

from __future__ import annotations

import os
from pathlib import Path

from anatomy_guided.config.schema import PartitionConfig, StemConfig
from anatomy_guided.encoder.anatomic_order import load_order_file
from anatomy_guided.models.anatomy_guided import _build_encoder
from anatomy_guided.models.mask_head import StemMaskHead
from anatomy_guided.models.partition import (
    GroundTruthPartitioner,
    PredictedPartitioner,
)
from anatomy_guided.models.stem import ConvStem
from anatomy_guided.models.token_affinity import TokenOrganHead
from anatomy_guided.models.vlm import MambaVLM

from ..config.schema import RunConfigV3
from .text import CxrBertTextTower
from .v3_vlm import AnatomyGuidedV3VLM

__all__ = [
    "AnatomyGuidedV3VLM",
    "CxrBertTextTower",
    "build_module",
]


def _organ_order(run: RunConfigV3, num_organs: int) -> tuple[int, ...] | None:
    value = run.extras.organ_order_file
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = Path(os.environ.get("MODEL_ROOT", ".")) / path
    return load_order_file(path, num_organs)


def build_module(run: RunConfigV3, organ_names: list[str]) -> AnatomyGuidedV3VLM:
    """Assemble the v3 module from the v3 config and the stable core."""
    seg_cfg = run.model.seg_decoder
    if seg_cfg is None:
        raise ValueError("ag-vlm-v3 requires model.seg_decoder")
    stem_cfg = run.model.stem or StemConfig()
    partition_cfg = run.model.partition or PartitionConfig()

    encoder = _build_encoder(run.model, run.training)
    text_tower = CxrBertTextTower(
        name=run.model.text_encoder_name,
        proj_dim=run.model.embed_dim,
        max_length=run.model.max_txt_len,
        train_projection=run.model.train_text_projection,
        trainable_layers=run.extras.text_tower_trainable_layers,
        train_layer_norms=run.extras.text_tower_train_layer_norms,
    )
    base = MambaVLM(
        organ_names=organ_names,
        encoder=encoder,
        text_tower=text_tower,
        learning_rate=run.training.learning_rate,
        min_lr=run.training.min_lr,
        warmup_steps=run.training.warmup_steps,
        weight_decay=run.training.weight_decay,
        learnable_logit_scale=run.model.learnable_logit_scale,
    )

    stem = ConvStem(
        in_channels=1,
        out_channels=stem_cfg.channels,
        patch_size=run.model.patch_size,
        blocks=stem_cfg.blocks,
    )
    mask_head = StemMaskHead(
        channels=stem_cfg.channels,
        num_organs=len(organ_names),
        patch_size=run.model.patch_size,
        hidden=seg_cfg.decoder_channels[0],
        use_checkpoint=seg_cfg.gradient_checkpointing,
        order=run.model.raster_order,
    )
    token_head = TokenOrganHead(
        encoder.embed_dim, len(organ_names), hidden=stem_cfg.head_hidden
    )
    partitioner = PredictedPartitioner(organ_names, partition_cfg)
    teacher = (
        GroundTruthPartitioner(organ_names, partition_cfg)
        if partition_cfg.source == "ground_truth"
        else None
    )
    order = _organ_order(run, len(organ_names))

    return AnatomyGuidedV3VLM(
        base,
        stem,
        mask_head,
        token_head,
        partitioner,
        seg_cfg,
        stem_cfg,
        teacher,
        scan_order=run.model.scan_order,
        extras=run.extras,
        train_cfg=run.training,
        organ_order=order,
    )
