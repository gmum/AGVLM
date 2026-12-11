"""Stem + trunk features for the decoder evaluation."""

from __future__ import annotations

from typing import Any

import torch

from eval.contracts.model import TokenFeatures
from eval.models.decoder.features import DecoderFeatures

__all__ = ["DecoderFeatures", "ag_decoder_features"]


def ag_decoder_features(module: Any, batch: dict[str, Any]) -> DecoderFeatures:
    """The model's own encode path, with gradients for decoder fine-tuning."""
    from anatomy_guided.encoder.patch_embed import ADAPTIVE_EDGES
    from anatomy_guided.models.token_masks import gather_token_order

    image = batch["image"]
    stem = module.stem(image)
    _, tokens = module._encode(image, None, features=stem)
    layout = module._layout
    perm = module._perm
    if layout is None or perm is None:
        raise RuntimeError(
            "the anatomy-guided model did not retain its token layout"
        )

    centers = gather_token_order(layout["center"], perm, dim=1).float()
    tier = gather_token_order(layout["tier"], perm, dim=1).long()
    layout_valid = gather_token_order(layout["valid"], perm, dim=1).bool()
    token_valid = module._token_valid
    valid = layout_valid if token_valid is None else layout_valid & token_valid.bool()
    edges = torch.as_tensor(
        ADAPTIVE_EDGES, device=centers.device, dtype=torch.int32
    )[tier]
    extents = edges.unsqueeze(-1).expand(-1, -1, 3).contiguous()
    depth, height, width = (int(v) for v in image.shape[2:])
    edge0 = int(ADAPTIVE_EDGES[0])

    return DecoderFeatures(
        stem=stem,
        tokens=TokenFeatures(
            tokens=tokens,
            valid=valid,
            centers=centers,
            extents=extents,
            volume_shape=(depth, height, width),
            patch_size=(edge0, edge0, edge0),
        ),
    )
