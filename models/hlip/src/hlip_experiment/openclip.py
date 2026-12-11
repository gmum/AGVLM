"""Building the upstream model, with the released CT recipe applied."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from open_clip import create_model_and_transforms, get_model_config, get_tokenizer
from open_clip.factory import add_model_config
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from transformers import AutoModel

from .config.schema import ModelConfig, TrainConfig

__all__ = [
    "CXR_BERT",
    "imagenet_affine",
    "load_upstream",
    "upstream_config_root",
    "upstream_root",
]

CXR_BERT = "microsoft/BiomedVLP-CXR-BERT-specialized"


def upstream_root() -> Path:
    """The upstream checkout, from ``MODEL_UPSTREAM`` (``use_model`` exports it)."""
    raw = os.environ.get("MODEL_UPSTREAM")
    if not raw or not Path(raw).is_dir():
        raise RuntimeError(
            "MODEL_UPSTREAM is unset or not a directory; point MODEL_UPSTREAM at the "
            "upstream submodule to put the checkout on PYTHONPATH"
        )
    return Path(raw)


def upstream_config_root() -> Path:
    """Where upstream keeps its architecture JSONs, registered by absolute path."""
    return upstream_root() / "src" / "hlip" / "model_configs"


def imagenet_affine() -> tuple[torch.Tensor, torch.Tensor]:
    """The scalar mean and std upstream applies after its HU window."""
    return (
        torch.tensor(IMAGENET_DEFAULT_MEAN).mean(),
        torch.tensor(IMAGENET_DEFAULT_STD).mean(),
    )


def _register_upstream_configs() -> None:
    add_model_config(upstream_config_root())


def _vision_cfg(config: ModelConfig) -> dict[str, Any]:
    """The vision half of upstream's JSON, as open_clip read it."""
    _register_upstream_configs()
    document = get_model_config(config.variant)
    if document is None:
        raise RuntimeError(
            f"upstream has no model config named {config.variant!r}; looked in "
            f"{upstream_config_root()}"
        )
    return document["vision_cfg"]


def _build_trunk(config: ModelConfig, *, pretrained: bool) -> nn.Module:
    """Upstream's vision trunk, at the contract's token size."""
    import timm

    vision_cfg = _vision_cfg(config)
    trunk = timm.create_model(
        vision_cfg["timm_model_name"],
        pretrained=pretrained,
        drop_path_rate=vision_cfg.get("timm_drop_path", 0.0),
        patch_drop_rate=0.0,
        patch_size=tuple(config.patch_size),
        img_size=tuple(config.encoder_size),
    )
    trunk.reset_classifier(0, global_pool=vision_cfg.get("timm_pool", "token"))
    return trunk


def load_upstream(config: ModelConfig, *, pretrained: bool = True) -> nn.Module:
    """The model named by ``config.variant``, from upstream's JSON."""
    from hlip import visual_encoder  # noqa: F401  registers the timm variants

    _register_upstream_configs()
    model, _, _ = create_model_and_transforms(
        config.variant,
        output_dict=True,
        pretrained_image=False,
        pretrained_text=False,
    )
    trunk = _build_trunk(config, pretrained=pretrained)
    head_width = model.visual.head[-1].in_features
    if trunk.num_features != head_width:
        raise RuntimeError(
            f"rebuilt trunk emits {trunk.num_features} features, but the adapter "
            f"head expects {head_width}; the forward projection would not fit"
        )
    model.visual.trunk = trunk
    return model


def swap_cxr_bert(model: nn.Module, name: str = CXR_BERT) -> None:
    """Replace the config's text transformer with CXR-BERT."""
    cxr_bert = AutoModel.from_pretrained(name, trust_remote_code=True).bert
    model.text.transformer = cxr_bert


def build_open_clip(
    config: ModelConfig, training: TrainConfig, *, pretrained: bool = True
) -> tuple[nn.Module, Any]:
    """The model and tokenizer a run trains, with upstream's recipe applied."""
    model = load_upstream(config, pretrained=pretrained)
    swap_cxr_bert(model)
    model.lock_text_tower(unlocked_layers=0, freeze_layer_norm=False)
    if training.gradient_checkpointing:
        model.set_grad_checkpointing()

    tokenizer = get_tokenizer(config.variant, trust_remote_code=True)
    return model, tokenizer


def trainable_report(model: nn.Module) -> tuple[int, int]:
    """Trainable and frozen parameter counts, for one line of the log."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return trainable, frozen
