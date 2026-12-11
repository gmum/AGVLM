"""Patch-embed stem + CT-ViT tokens for ct-clip decoder evaluation."""

from __future__ import annotations

from typing import Any


from eval.harness.features import regular_token_features
from eval.models.decoder.features import DecoderFeatures

__all__ = ["ct_clip_decoder_features"]


def ct_clip_decoder_features(
    adapter: Any, batch: dict[str, Any]
) -> DecoderFeatures:
    """Conv/linear patch embed as stem; encoded spatial tokens as bottleneck."""
    image = batch["image"]
    videos = adapter.model.prepare_image(batch)
    vit = adapter.model.clip.visual_transformer

    embedded = vit.to_patch_emb(videos)
    stem = embedded.permute(0, 4, 2, 3, 1).contiguous()

    tokens_5d = vit(videos, return_encoded_tokens=True)
    tokens = tokens_5d.permute(0, 2, 3, 1, 4).reshape(
        tokens_5d.shape[0],
        tokens_5d.shape[2] * tokens_5d.shape[3] * tokens_5d.shape[1],
        tokens_5d.shape[-1],
    )
    lr, ap, si = (int(v) for v in image.shape[2:5])
    patch = tuple(int(v) for v in adapter.model.patch_size)
    grid = (lr // patch[0], ap // patch[1], si // patch[2])
    return DecoderFeatures(
        stem=stem,
        tokens=regular_token_features(
            tokens,
            grid,
            patch,
            order="channel_major",
            volume_shape=(lr, ap, si),
        ),
    )
