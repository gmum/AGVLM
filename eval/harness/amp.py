"""Mixed-precision evaluation setting."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch

AMP_CHOICES = ("none", "bf16", "fp16")

_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


def parse_amp(value: str | None) -> str:
    """Normalise an env/CLI value; an empty value means no autocast."""
    raw = (value or "none").strip().lower()
    if raw in ("", "0", "false", "off"):
        return "none"
    if raw not in AMP_CHOICES:
        raise ValueError(f"AMP must be one of {AMP_CHOICES}, got {value!r}")
    return raw


def amp_context(device: str | torch.device, amp: str) -> Any:
    """Autocast context for ``amp``; a no-op context for ``none``."""
    if amp == "none":
        return nullcontext()
    target = torch.device(device)
    if target.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type=target.type, dtype=_DTYPES[amp])
