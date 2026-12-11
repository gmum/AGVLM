"""Assemble upstream MerlinArchitecture for training."""

from __future__ import annotations

import torch
from merlin.models.build import MerlinArchitecture

from .config.schema import ModelConfig

__all__ = ["build_architecture", "freeze_unused", "trainable_report"]


def build_architecture(model_cfg: ModelConfig) -> MerlinArchitecture:
    """Fresh MerlinArchitecture with I3D ImageNet init (no released CLIP weights)."""
    if model_cfg.text_encoder_name != "yikuan8/Clinical-Longformer":
        raise ValueError(
            "upstream MerlinArchitecture hardcodes Clinical-Longformer; "
            f"got model.text_encoder_name={model_cfg.text_encoder_name!r}"
        )
    if model_cfg.max_txt_len != 1024:
        raise ValueError(
            "upstream TextEncoder hardcodes max_length=1024; "
            f"got model.max_txt_len={model_cfg.max_txt_len}"
        )
    architecture = MerlinArchitecture(init_logit_scale=model_cfg.init_logit_scale)
    freeze_unused(architecture, ehr_loss_weight=model_cfg.ehr_loss_weight)
    return architecture


def freeze_unused(
    architecture: MerlinArchitecture, *, ehr_loss_weight: float
) -> None:
    """Freeze heads upstream builds but this objective never reads."""
    text = architecture.encode_text.text_encoder
    if getattr(text, "pooler", None) is not None:
        for param in text.pooler.parameters():
            param.requires_grad = False
    for name, param in text.named_parameters():
        if "_global" in name:
            param.requires_grad = False

    if ehr_loss_weight <= 0:
        classifier = architecture.encode_image.i3_resnet.classifier
        for param in classifier.parameters():
            param.requires_grad = False


def trainable_report(module: torch.nn.Module) -> tuple[int, int]:
    """``(trainable, frozen)`` parameter counts."""
    trainable = 0
    frozen = 0
    for param in module.parameters():
        n = param.numel()
        if param.requires_grad:
            trainable += n
        else:
            frozen += n
    return trainable, frozen
