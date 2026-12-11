"""Conv patch-embed grid + ViT tokens for fvlm decoder evaluation."""

from __future__ import annotations

from typing import Any

from eval.harness.features import regular_token_features
from eval.models.decoder.features import DecoderFeatures

__all__ = ["fvlm_decoder_features"]


def fvlm_decoder_features(adapter: Any, batch: dict[str, Any]) -> DecoderFeatures:
    """Patch-embed feature volume as stem; final trunk tokens as bottleneck."""
    image = batch["image"]
    patch_emb = adapter.model.encoder.vit.patch_embedding
    stem = patch_emb.patch_embeddings(image)
    tokens, _ = adapter.model.encoder(image)
    spatial = tuple(int(v) for v in image.shape[2:])
    grid = tuple(
        int(s // p) for s, p in zip(spatial, adapter.patch_size, strict=True)
    )
    return DecoderFeatures(
        stem=stem,
        tokens=regular_token_features(
            tokens,
            grid,
            adapter.patch_size,
            order=adapter.raster_order,
            volume_shape=spatial,
        ),
    )
