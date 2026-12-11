"""Initialising the trunk from MAE's ImageNet ViT."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "MAE_BASE_URL",
    "load_mae_weights",
    "position_embedding",
    "resolve_checkpoint",
    "transplant",
]

MAE_BASE_URL = "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth"

Size3 = tuple[int, int, int]

_OFF_WORDS = {"off", "false", "none", "null", "no"}

MAE_GRID = (14, 14)

DEFAULT_FILENAME = "mae_pretrain_vit_base.pth"


def resolve_checkpoint(value: str | bool | None) -> Path | None:
    """Turn the config value into a checkpoint path, or ``None`` for random init."""
    from ..config.paths import ASSETS, resolve_path

    if isinstance(value, bool):
        if not value:
            return None
        path = ASSETS / DEFAULT_FILENAME
    elif value is None:
        path = ASSETS / DEFAULT_FILENAME
    else:
        text = str(value).strip()
        if text.lower() in _OFF_WORDS:
            return None
        path = resolve_path(text)

    if not path.is_file():
        raise FileNotFoundError(
            f"MAE checkpoint not found: {path}. Run "
            f"`python -m fvlm.assets download`, or set model.mae_checkpoint to "
            f"one of {sorted(_OFF_WORDS)} to train the trunk from scratch."
        )
    return path


def position_embedding(
    mae_pos_embed: torch.Tensor, grid: Size3, dim: int
) -> torch.Tensor:
    """The checkpoint's 14x14 plane as one row per cell of a ``grid`` token grid."""
    plane = mae_pos_embed[:, 1:].reshape(1, dim, *MAE_GRID)
    stretched = F.interpolate(
        plane.unsqueeze(2), size=grid, mode="trilinear", align_corners=False
    )
    return stretched.flatten(2).transpose(1, 2)


def _mlp_key_prefix(block: nn.Module) -> list[str]:
    """State-dict prefixes of a block's MLP linears, in feedforward order."""
    linears = [
        name
        for name, module in block.mlp.named_modules()
        if isinstance(module, nn.Linear)
    ]
    if len(linears) != 2:
        raise ValueError(
            f"expected two linears in the block MLP, found {linears}"
        )
    return linears


def transplant(
    encoder: nn.Module, state: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Map MAE's ViT-base state dict onto the trunk's own keys."""
    target = encoder.state_dict()
    mapped: dict[str, torch.Tensor] = {}

    for block_index, block in enumerate(encoder.blocks):
        prefix = f"blocks.{block_index}."
        for part in ("norm1", "norm2"):
            for param in ("weight", "bias"):
                key = f"{prefix}{part}.{param}"
                mapped[key] = state[f"{prefix}{part}.{param}"]
        for param in ("weight", "bias"):
            mapped[f"{prefix}attn.qkv.{param}"] = state[f"{prefix}attn.qkv.{param}"]
            mapped[f"{prefix}attn.out_proj.{param}"] = state[
                f"{prefix}attn.proj.{param}"
            ]
        fc1, fc2 = _mlp_key_prefix(block)
        for mae_fc, key_prefix in (("fc1", fc1), ("fc2", fc2)):
            for param in ("weight", "bias"):
                mapped[f"{prefix}mlp.{key_prefix}.{param}"] = state[
                    f"{prefix}mlp.{mae_fc}.{param}"
                ]

    for param in ("weight", "bias"):
        mapped[f"norm.{param}"] = state[f"norm.{param}"]

    absent = sorted(set(mapped) - set(target))
    if absent:
        raise KeyError(
            "the trunk has no module for these transplanted weights; MONAI's "
            f"transformer block layout has changed: {absent}"
        )

    return mapped


def load_mae_weights(
    encoder: nn.Module, checkpoint: str | Path, grid: Size3
) -> dict[str, Any]:
    """Copy the MAE weights into ``encoder`` and report what did not come over."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("model", payload)
    dim = encoder.patch_embedding.position_embeddings.shape[-1]

    mapped = transplant(encoder, state)
    mapped["patch_embedding.position_embeddings"] = position_embedding(
        state["pos_embed"], tuple(grid), dim  # type: ignore[arg-type]
    )

    result = encoder.load_state_dict(mapped, strict=False)
    return {
        "loaded": len(mapped),
        "missing": list(result.missing_keys),
        "unexpected": list(result.unexpected_keys),
    }
