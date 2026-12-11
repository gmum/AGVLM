"""Assemble upstream CT-CLIP for training."""

from __future__ import annotations

import torch
from ct_clip import CTCLIP
from transformer_maskgit.ctvit import CTViT
from transformers import BertModel

from .config.schema import ModelConfig

__all__ = ["build_clip", "build_ctvit", "build_text_encoder", "trainable_report"]

CXR_BERT_NAME = "microsoft/BiomedVLP-CXR-BERT-specialized"
CXR_BERT_DIM = 768
CXR_BERT_MAX_TOKENS = 512


def build_ctvit(model_cfg: ModelConfig) -> CTViT:
    """Fresh CT-ViT at the contract's token geometry."""
    return CTViT(
        dim=model_cfg.visual_dim,
        codebook_size=model_cfg.codebook_size,
        image_size=model_cfg.image_size,
        patch_size=model_cfg.spatial_patch_size,
        temporal_patch_size=model_cfg.temporal_patch_size,
        spatial_depth=model_cfg.spatial_depth,
        temporal_depth=model_cfg.temporal_depth,
        dim_head=model_cfg.dim_head,
        heads=model_cfg.heads,
        channels=1,
    )


def build_text_encoder(model_cfg: ModelConfig) -> BertModel:
    """The paper's CXR-BERT, with its released pretrained weights."""
    return BertModel.from_pretrained(model_cfg.text_encoder_name)


def build_clip(model_cfg: ModelConfig) -> CTCLIP:
    """Upstream CTCLIP over a fresh CT-ViT and pretrained CXR-BERT."""
    if model_cfg.text_encoder_name != CXR_BERT_NAME:
        raise ValueError(
            "upstream CTCLIP hardcodes its tokenizer to "
            f"{CXR_BERT_NAME}; got {model_cfg.text_encoder_name!r}"
        )
    if model_cfg.text_dim != CXR_BERT_DIM:
        raise ValueError(
            f"upstream CXR-BERT emits {CXR_BERT_DIM} dimensions; "
            f"got model.text_dim={model_cfg.text_dim}"
        )
    if model_cfg.max_txt_len > CXR_BERT_MAX_TOKENS:
        raise ValueError(
            f"upstream CXR-BERT supports {CXR_BERT_MAX_TOKENS} tokens; "
            f"got model.max_txt_len={model_cfg.max_txt_len}"
        )
    return CTCLIP(
        image_encoder=build_ctvit(model_cfg),
        text_encoder=build_text_encoder(model_cfg),
        dim_text=model_cfg.text_dim,
        dim_image=model_cfg.dim_image,
        dim_latent=model_cfg.latent_dim,
        channels=1,
        text_has_cls_token=False,
        visual_has_cls_token=False,
        text_seq_len=model_cfg.max_txt_len,
        text_pad_id=0,
        use_all_token_embeds=False,
        downsample_image_embeds=False,
        extra_latent_projection=False,
        decoupled_contrastive_learning=False,
        use_mlm=False,
        use_visual_ssl=False,
    )


def trainable_report(module: torch.nn.Module) -> tuple[int, int]:
    """``(trainable, frozen)`` parameter counts."""
    trainable = 0
    frozen = 0
    for param in module.parameters():
        if param.requires_grad:
            trainable += param.numel()
        else:
            frozen += param.numel()
    return trainable, frozen
