"""The vision trunk: the upstream ViT, run at the crop geometry we have."""

from __future__ import annotations

import torch
import torch.nn as nn
from lavis.models.blip_models.vit import ViT
from torch.utils.checkpoint import checkpoint

from ..config.schema import ModelConfig, TrainConfig
from .mae import load_mae_weights, resolve_checkpoint
from .pos_embed import GridPatchEmbedding

__all__ = ["FvlmEncoder", "GridViT"]

Size3 = tuple[int, int, int]


class GridViT(ViT):
    """The vendored ViT with a position embedding that survives another grid."""

    def __init__(
        self,
        *,
        in_channels: int = 1,
        img_size: Size3,
        patch_size: Size3,
        hidden_size: int = 768,
        mlp_dim: int = 3072,
        num_layers: int = 12,
        num_heads: int = 12,
        dropout_rate: float = 0.0,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout_rate=dropout_rate,
            qkv_bias=qkv_bias,
        )
        grid = tuple(
            extent // patch
            for extent, patch in zip(img_size, patch_size, strict=True)
        )
        self.patch_embedding = GridPatchEmbedding(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            proj_type="conv",
            pos_embed_type="learnable",
            dropout_rate=dropout_rate,
            spatial_dims=3,
            grid=grid,  # type: ignore[arg-type]
        )


class FvlmEncoder(nn.Module):
    """ViT trunk that returns its tokens plus the depth levels the readout reads."""

    def __init__(self, model: ModelConfig, training: TrainConfig) -> None:
        super().__init__()
        self.vit = GridViT(
            in_channels=1,
            img_size=model.img_size,
            patch_size=model.patch_size,
            hidden_size=model.encoder_embed_dim,
            mlp_dim=model.encoder_mlp_dim,
            num_layers=model.encoder_depth,
            num_heads=model.encoder_heads,
            dropout_rate=model.encoder_dropout,
            qkv_bias=model.qkv_bias,
        )
        for block in self.vit.blocks:
            block.attn.use_flash_attention = True

        self.patch_size: Size3 = tuple(model.patch_size)  # type: ignore[assignment]
        self.embed_dim = model.encoder_embed_dim
        self.tap_blocks = model.tap_blocks
        self.gradient_checkpointing = training.gradient_checkpointing

        checkpoint = resolve_checkpoint(model.mae_checkpoint)
        if checkpoint is not None:
            report = load_mae_weights(self.vit, checkpoint, model.grid)
            print(
                f"[MAE] loaded {report['loaded']} tensors from {checkpoint} "
                f"(missing={len(report['missing'])}, "
                f"unexpected={len(report['unexpected'])})",
                flush=True,
            )

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """``(B, 1, D, H, W)`` -> final tokens and the tapped levels."""
        x = self.vit.patch_embedding(image)
        levels: list[torch.Tensor] = []
        checkpointing = self.gradient_checkpointing and self.training

        for index, block in enumerate(self.vit.blocks):
            x = (
                checkpoint(block, x, use_reentrant=False)
                if checkpointing
                else block(x)
            )
            if index in self.tap_blocks:
                levels.append(x)

        x = self.vit.norm(x)
        levels.append(x)
        return x, levels
