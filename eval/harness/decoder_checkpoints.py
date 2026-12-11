"""Checkpoint I/O for decoder fine-tunes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

__all__ = [
    "DECODER_ROOT_NAME",
    "assert_decoder_path",
    "decoder_run_dir",
    "load_decoder_bundle",
    "save_decoder_bundle",
]

DECODER_ROOT_NAME = "eval-decoder"

_FORBIDDEN_FRAGMENTS = (
    "/experiments/",
    "/pretrained-ckpts/",
    "/experiments\\",
    "\\pretrained-ckpts\\",
)


def _scratch_base() -> Path:
    env = os.environ.get("SCRATCH_BASE") or os.environ.get("SCRATCH")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "logs" / "eval-decoder-local"


def decoder_root() -> Path:
    return _scratch_base() / DECODER_ROOT_NAME


def decoder_run_dir(
    model: str,
    ckpt_tag: str,
    *,
    dataset: str,
) -> Path:
    """``$SCRATCH_BASE/eval-decoder/<dataset>/<model>/<ckpt>``."""
    safe_dataset = (dataset or "unknown").replace("/", "_")
    safe_model = model.replace("/", "_")
    safe_ckpt = (ckpt_tag or "last").replace("/", "_")
    path = decoder_root() / safe_dataset / safe_model / safe_ckpt
    assert_decoder_path(path)
    return path


def assert_decoder_path(path: Path) -> Path:
    """Refuse any destination outside the eval-decoder root or under forbidden trees."""
    resolved = path.resolve()
    root = decoder_root().resolve()
    text = str(resolved)
    for fragment in _FORBIDDEN_FRAGMENTS:
        if fragment in text:
            raise RuntimeError(
                f"refusing decoder checkpoint path under forbidden tree: {resolved}"
            )
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise RuntimeError(
            f"decoder checkpoints must live under {root}; got {resolved}"
        ) from exc
    return resolved


def save_decoder_bundle(
    path: Path,
    *,
    vision_state: dict[str, Any],
    decoder_state: dict[str, Any],
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write a fine-tune bundle; creates parent dirs after path checks."""
    target = assert_decoder_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "vision": vision_state,
        "decoder": decoder_state,
        "meta": meta or {},
    }
    torch.save(payload, target)
    return target


def load_decoder_bundle(path: Path) -> dict[str, Any]:
    """Load a bundle previously written by :func:`save_decoder_bundle`."""
    target = assert_decoder_path(path)
    if not target.is_file():
        raise FileNotFoundError(target)
    return torch.load(target, map_location="cpu", weights_only=False)
