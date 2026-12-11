"""Per-crop ViT stem grid + crop tokens for SPECTRE decoder evaluation."""

from __future__ import annotations

from typing import Any


from eval.harness.features import regular_token_features
from eval.models.decoder.features import DecoderFeatures

__all__ = ["spectre_decoder_features"]


def spectre_decoder_features(
    adapter: Any, batch: dict[str, Any]
) -> DecoderFeatures:
    """Assemble per-crop patch tokens into a stem grid; crop CLS as bottleneck."""
    image = batch["image"]
    crops, grid = adapter.model.prepare_image(batch)
    batch_size, n_crops, channels, c_h, c_w, c_d = crops.shape
    n_h, n_w, n_d = (int(v) for v in grid)
    if n_crops != n_h * n_w * n_d:
        raise ValueError(
            f"SPECTRE crop count {n_crops} != grid {grid} product {n_h * n_w * n_d}"
        )

    flat = crops.reshape(batch_size * n_crops, channels, c_h, c_w, c_d)
    tokens = adapter.model.siglip.backbone_image(flat)
    if tokens.ndim != 3 or tokens.shape[1] < 2:
        raise ValueError(
            f"expected backbone tokens (B*N, 1+P, C), got {tuple(tokens.shape)}"
        )

    patch = tuple(int(v) for v in adapter.run_config.model.patch_size)
    local = tuple(c // p for c, p in zip((c_h, c_w, c_d), patch, strict=True))
    expected_patches = local[0] * local[1] * local[2]
    patch_tokens = tokens[:, 1:, :]
    if patch_tokens.shape[1] != expected_patches:
        raise ValueError(
            f"SPECTRE crop patch count {patch_tokens.shape[1]} != "
            f"{local} product {expected_patches}"
        )
    dim = int(patch_tokens.shape[-1])
    spatial = patch_tokens.view(
        batch_size, n_h, n_w, n_d, local[0], local[1], local[2], dim
    )
    stem = (
        spatial.permute(0, 7, 1, 4, 2, 5, 3, 6)
        .contiguous()
        .view(
            batch_size,
            dim,
            n_h * local[0],
            n_w * local[1],
            n_d * local[2],
        )
    )

    cls = tokens[:, 0, :].view(batch_size, n_crops, dim)
    lr, ap, si = (int(v) for v in image.shape[2:5])
    crop_size = (int(c_h), int(c_w), int(c_d))
    return DecoderFeatures(
        stem=stem,
        tokens=regular_token_features(
            cls,
            (n_h, n_w, n_d),
            crop_size,
            order="channel_major",
            volume_shape=(lr, ap, si),
        ),
    )
