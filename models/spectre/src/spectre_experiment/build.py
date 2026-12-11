"""Assemble upstream's SigLIP stack the way ``pretrain_siglip.py`` does."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import spectre.models as models
import torch
import torch.nn as nn
from safetensors import safe_open
from spectre.ssl.frameworks import SigLIP
from spectre.ssl.losses import SigLIPLoss
from spectre.utils import add_lora_adapters, resample_patch_embed
from transformers import Qwen2TokenizerFast, Qwen3Config, Qwen3Model

from .checkpointing import CheckpointedBackbone
from .config.paths import resolve_path
from .config.schema import ModelConfig, TrainConfig
from .loss import PaperSigLIPLoss

__all__ = [
    "QWEN3_CONFIG",
    "SpectreBundle",
    "build_siglip",
    "build_tokenizer",
    "trainable_report",
]

QWEN3_CONFIG: dict[str, Any] = {
    "_attn_implementation_autoset": True,
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151643,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "initializer_range": 0.02,
    "intermediate_size": 3072,
    "max_position_embeddings": 32768,
    "max_window_layers": 28,
    "model_type": "qwen3",
    "num_attention_heads": 16,
    "num_hidden_layers": 28,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 1000000,
    "sliding_window": None,
    "tie_word_embeddings": True,
    "torch_dtype": "float32",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 151669,
}


class SpectreBundle:
    """SigLIP module, criterion, and the tokenizer that feeds it."""

    __slots__ = ("criterion", "model", "tokenizer")

    def __init__(
        self,
        model: SigLIP,
        criterion: SigLIPLoss,
        tokenizer: Any,
    ) -> None:
        self.model = model
        self.criterion = criterion
        self.tokenizer = tokenizer


def build_tokenizer(model_cfg: ModelConfig) -> Any:
    """Qwen2 tokenizer matching upstream's SigLIP collate."""
    return Qwen2TokenizerFast.from_pretrained(model_cfg.text_tokenizer)


def _load_qwen_weights(backbone: Qwen3Model, weights_path: Path) -> None:
    payload: dict[str, torch.Tensor] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if "lm_head" in key or "model.embed_tokens" in key:
                continue
            payload[key] = handle.get_tensor(key)
    msg = backbone.load_state_dict(payload, strict=True)
    print(f"[MODEL] Qwen3 weights from {weights_path}: {msg}", flush=True)


def _build_image_backbone(
    model_cfg: ModelConfig, *, pretrained: bool
) -> tuple[nn.Module, int]:
    if not (
        hasattr(models, model_cfg.architecture)
        and model_cfg.architecture.startswith("vit")
    ):
        raise NotImplementedError(
            f"model.architecture={model_cfg.architecture!r} is not a spectre vit_*"
        )
    weights = model_cfg.pretrained_weights if pretrained else None
    checkpoint: str | None = None
    if weights:
        if "://" in weights:
            checkpoint = weights
        else:
            path = resolve_path(weights)
            if not path.is_file():
                raise FileNotFoundError(
                    f"image backbone weights not found: {path}; run "
                    "`python -m spectre_experiment.assets` or submit setup.sub"
                )
            checkpoint = str(path)

    kwargs = {
        "num_classes": 0,
        "global_pool": "",
        "pos_embed": "rope",
        "rope_kwargs": {
            "base": 1000.0,
            "rescale_coords": 2.0,
        },
        "init_values": model_cfg.backbone_layer_scale_init_value,
    }
    crop_size = tuple(int(v) for v in model_cfg.crop_size)
    patch_size = tuple(int(v) for v in model_cfg.patch_size)
    backbone = getattr(models, model_cfg.architecture)(
        checkpoint_path_or_url=checkpoint,
        **kwargs,
    )
    _set_contract_geometry(backbone, crop_size, patch_size)

    got_img = tuple(int(v) for v in backbone.patch_embed.img_size)
    got_patch = tuple(int(v) for v in backbone.patch_embed.patch_size)
    if got_img != crop_size or got_patch != patch_size:
        raise ValueError(
            f"backbone geometry is img_size={got_img} patch_size={got_patch}, "
            f"expected img_size={crop_size} patch_size={patch_size}"
        )
    return backbone, int(backbone.embed_dim)


def _set_contract_geometry(
    backbone: nn.Module,
    crop_size: tuple[int, int, int],
    patch_size: tuple[int, int, int],
) -> None:
    """Move a loaded trunk from its checkpoint geometry to the contract's."""
    patch_embed = backbone.patch_embed
    current_patch = tuple(int(v) for v in patch_embed.patch_size)
    if current_patch != patch_size:
        weight = resample_patch_embed(patch_embed.proj.weight, list(patch_size))
        projection = nn.Conv3d(
            patch_embed.proj.in_channels,
            patch_embed.proj.out_channels,
            kernel_size=patch_size,
            stride=patch_size,
            bias=patch_embed.proj.bias is not None,
            device=patch_embed.proj.weight.device,
            dtype=patch_embed.proj.weight.dtype,
        )
        with torch.no_grad():
            projection.weight.copy_(weight)
            if patch_embed.proj.bias is not None:
                projection.bias.copy_(patch_embed.proj.bias)
        patch_embed.proj = projection
        patch_embed.patch_size = patch_size

    patch_embed.img_size = crop_size
    grid = tuple(size // patch for size, patch in zip(crop_size, patch_size, strict=True))
    patch_embed.grid_size = grid
    patch_embed.num_patches = grid[0] * grid[1] * grid[2]
    if getattr(backbone, "pos_embed", None) is not None:
        raise NotImplementedError(
            "resampling a learned positional table is not implemented; "
            "SPECTRE uses RoPE"
        )


def _build_feature_comb(
    model_cfg: ModelConfig, image_embed_dim: int
) -> nn.Module | None:
    if not model_cfg.use_feature_comb:
        return None
    return models.FeatureVisionTransformer(
        patch_dim=image_embed_dim * 2,
        num_classes=0,
        global_pool="",
        pos_embed="rope",
        rope_kwargs={
            "base": 100.0,
            "rescale_coords": 2.0,
        },
        init_values=model_cfg.combiner_layer_scale_init_value,
        embed_dim=model_cfg.feature_comb_embed_dim,
        depth=model_cfg.feature_comb_num_layers,
        num_heads=model_cfg.feature_comb_num_heads,
    )


def _build_text_backbone(
    model_cfg: ModelConfig, *, pretrained: bool
) -> tuple[Qwen3Model, int]:
    backbone = Qwen3Model(Qwen3Config.from_dict(QWEN3_CONFIG))
    if pretrained:
        if not model_cfg.text_encoder_weights:
            raise ValueError(
                "model.text_encoder_weights is unset; run "
                "`python -m spectre_experiment.assets` or pass a safetensors path"
            )
        weights = resolve_path(model_cfg.text_encoder_weights)
        if not weights.is_file():
            raise FileNotFoundError(
                f"Qwen weights not found: {weights}; "
                "run `python -m spectre_experiment.assets`"
            )
        _load_qwen_weights(backbone, weights)

    if model_cfg.use_lora and model_cfg.lora_r > 0:
        add_lora_adapters(
            backbone,
            r=model_cfg.lora_r,
            lora_alpha=model_cfg.lora_alpha,
            lora_dropout=model_cfg.lora_dropout,
            target_keywords=tuple(model_cfg.lora_target_keywords),
        )
        for name, param in backbone.named_parameters():
            param.requires_grad = "lora_" in name
    else:
        for param in backbone.parameters():
            param.requires_grad = False
        backbone.eval()

    return backbone, int(backbone.config.hidden_size)


def build_siglip(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig | None = None,
    *,
    pretrained: bool = True,
) -> SpectreBundle:
    """Build SigLIP + the paper's SigLIP criterion + tokenizer."""
    image_backbone, image_embed_dim = _build_image_backbone(
        model_cfg, pretrained=pretrained
    )
    image_backbone = CheckpointedBackbone(
        image_backbone,
        enabled=train_cfg is not None and train_cfg.gradient_checkpointing,
    )
    feature_comb = _build_feature_comb(model_cfg, image_embed_dim)
    text_backbone, text_embed_dim = _build_text_backbone(
        model_cfg, pretrained=pretrained
    )

    if model_cfg.use_feature_comb:
        siglip_image_dim = model_cfg.feature_comb_embed_dim * 2
    else:
        siglip_image_dim = image_embed_dim * 2

    model = SigLIP(
        image_backbone=image_backbone,
        text_backbone=text_backbone,
        image_feature_comb=feature_comb,
        image_embed_dim=siglip_image_dim,
        text_embed_dim=text_embed_dim,
        projection_dim=model_cfg.projection_dim,
    )
    criterion = PaperSigLIPLoss(
        learnable_t=model_cfg.learnable_t,
        learnable_b=model_cfg.learnable_b,
        normalize=model_cfg.normalize,
        init_t=model_cfg.init_t,
        init_b=model_cfg.init_b,
    )
    return SpectreBundle(
        model=model,
        criterion=criterion,
        tokenizer=build_tokenizer(model_cfg),
    )


def trainable_report(module: nn.Module) -> tuple[int, int]:
    """``(trainable, frozen)`` parameter counts."""
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return trainable, total - trainable
