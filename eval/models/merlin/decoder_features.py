"""Layer4 stem + tokens for Merlin decoder evaluation (no early I3D skip)."""

from __future__ import annotations

from typing import Any

import torch

from eval.harness.features import regular_token_features
from eval.models.decoder.features import DecoderFeatures

__all__ = ["merlin_decoder_features"]


def merlin_decoder_features(adapter: Any, batch: dict[str, Any]) -> DecoderFeatures:
    """I3D layer4 volume as both stem skip and bottleneck tokens."""
    prepared = adapter.model.prepare_image(batch)
    i3 = adapter.arch.encode_image.i3_resnet
    x = prepared.permute(0, 1, 4, 2, 3)
    x = torch.cat((x, x, x), dim=1)
    x = i3.relu(i3.bn1(i3.conv1(x)))
    x = i3.maxpool(x)
    x = i3.layer1(x)
    x = i3.layer2(x)
    x = i3.layer3(x)
    x = i3.layer4(x)

    stem = x.permute(0, 1, 3, 4, 2).contiguous()

    f_si, f_lr, f_ap = (int(v) for v in x.shape[2:5])
    lr, ap, si = (int(v) for v in prepared.shape[2:5])
    stride_si = si // f_si
    stride_lr = lr // f_lr
    stride_ap = ap // f_ap
    if (stride_si * f_si, stride_lr * f_lr, stride_ap * f_ap) != (si, lr, ap):
        raise ValueError(
            "Merlin feature map does not divide the prepared volume: "
            f"prepared={(lr, ap, si)} feature={(f_si, f_lr, f_ap)}"
        )
    tokens = x.permute(0, 3, 4, 2, 1).reshape(
        x.shape[0], f_lr * f_ap * f_si, x.shape[1]
    )
    return DecoderFeatures(
        stem=stem,
        tokens=regular_token_features(
            tokens,
            (f_lr, f_ap, f_si),
            (stride_lr, stride_ap, stride_si),
            order="channel_major",
            volume_shape=(lr, ap, si),
        ),
    )
