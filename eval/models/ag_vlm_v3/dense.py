"""Dense token geometry for the anatomy-guided family."""

from __future__ import annotations

from typing import Any

import torch

from eval.contracts.model import TokenFeatures

__all__ = ["ag_token_features"]


def ag_token_features(module: Any, batch: dict[str, Any]) -> TokenFeatures:
    """Run the mask-free encode and package the tokens with their voxel boxes."""
    from anatomy_guided.encoder.patch_embed import ADAPTIVE_EDGES
    from anatomy_guided.models.token_masks import gather_token_order

    tokens, _ = module.encode_vision_with_masks(batch)
    layout = getattr(module, "_layout", None)
    perm = getattr(module, "_perm", None)
    if layout is None or perm is None:
        raise RuntimeError(
            "the anatomy-guided model did not retain its token layout; "
            "encode_vision_with_masks must run before encode_tokens"
        )

    centers = gather_token_order(layout["center"], perm, dim=1).float()
    tier = gather_token_order(layout["tier"], perm, dim=1).long()
    layout_valid = gather_token_order(layout["valid"], perm, dim=1).bool()
    token_valid = getattr(module, "_token_valid", None)
    if token_valid is None:
        token_valid = torch.ones_like(layout_valid)
    valid = layout_valid & token_valid.bool()

    edges = torch.as_tensor(
        ADAPTIVE_EDGES, device=centers.device, dtype=torch.int32
    )[tier]
    extents = edges.unsqueeze(-1).expand(-1, -1, 3).contiguous()
    depth, height, width = (int(v) for v in batch["image"].shape[2:])
    edge0 = int(ADAPTIVE_EDGES[0])
    return TokenFeatures(
        tokens=tokens,
        valid=valid,
        centers=centers,
        extents=extents,
        volume_shape=(depth, height, width),
        patch_size=(edge0, edge0, edge0),
    )
