"""Batch collation for the adaptive partition."""

from __future__ import annotations

from typing import Any

import torch

from anatomy_guided.encoder.patch_embed import ADAPTIVE_EDGES
from shared.data import padded_batch

__all__ = ["adaptive_batch"]


def adaptive_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad a batch to a partitionable extent and keep every training target."""
    align = ADAPTIVE_EDGES[-1]
    image = padded_batch(samples, "image", value=0.0, align=align)
    seg = padded_batch(samples, "seg", value=0, align=align)
    return {
        "image": image,
        "seg": seg,
        "token_order": None,
        "organ_abnormal_flags": torch.stack(
            [torch.as_tensor(sample["organ_abnormal_flags"]) for sample in samples]
        ),
        "text_input": [sample["text_input"] for sample in samples],
        "study_id": [sample["study_id"] for sample in samples],
        "dataset": [sample["dataset"] for sample in samples],
    }
