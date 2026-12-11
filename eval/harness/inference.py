"""Runtime-only inference knobs: TF32 and cuDNN autotuning."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

__all__ = ["configure_inference", "variant_name"]


def configure_inference(*, tf32: bool, cudnn_benchmark: bool) -> None:
    """Apply the process-wide knobs before the first measured forward."""
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
    if tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    logger.info(
        "inference flags: tf32=%s cudnn_benchmark=%s",
        tf32,
        cudnn_benchmark,
    )


def variant_name(*, amp: str, tf32: bool, cudnn_benchmark: bool) -> str:
    """A stable label for one run, e.g."""
    parts = [amp if amp != "none" else "fp32"]
    if tf32:
        parts.append("tf32")
    if cudnn_benchmark:
        parts.append("bench")
    return "-".join(parts)
