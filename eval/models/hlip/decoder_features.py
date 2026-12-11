"""Patch-embed grid + ViT tokens for hlip decoder evaluation."""

from __future__ import annotations

from typing import Any

from eval.harness.features import regular_token_features
from eval.models.decoder.features import DecoderFeatures

__all__ = ["hlip_decoder_features"]


def hlip_decoder_features(adapter: Any, batch: dict[str, Any]) -> DecoderFeatures:
    """Conv patch embed as stem skip; spatial ViT tokens as bottleneck."""
    prepared = adapter.model.prepare_image(batch)
    trunk = adapter.model.clip.visual.trunk
    b, n, c, si, ap, lr = (int(v) for v in prepared.shape)
    if n != 1:
        raise ValueError(f"hlip decoder expects one scan per study, got n={n}")
    flat = prepared.reshape(b * n, c, si, ap, lr)
    stem = trunk.patch_embed.proj(flat).permute(0, 1, 4, 3, 2).contiguous()

    features = trunk.forward_features(prepared)
    prefix = int(trunk.num_prefix_tokens)
    spatial = features[:, prefix:]
    patch = tuple(int(v) for v in adapter.run_config.model.patch_size)
    if patch[0] != patch[1] or patch[1] != patch[2]:
        raise ValueError(
            f"hlip token geometry assumes an isotropic patch, got {patch}"
        )
    grid_si, grid_ap, grid_lr = si // patch[0], ap // patch[1], lr // patch[2]
    tokens = spatial.reshape(
        spatial.shape[0], grid_si, grid_ap, grid_lr, spatial.shape[-1]
    )
    tokens = tokens.permute(0, 3, 2, 1, 4).reshape(
        spatial.shape[0], grid_lr * grid_ap * grid_si, spatial.shape[-1]
    )
    return DecoderFeatures(
        stem=stem,
        tokens=regular_token_features(
            tokens,
            (grid_lr, grid_ap, grid_si),
            (patch[0], patch[1], patch[2]),
            order="channel_major",
            volume_shape=(lr, ap, si),
        ),
    )
