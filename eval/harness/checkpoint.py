"""Loading a trained checkpoint into an evaluation adapter."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "CHECKPOINT_DIR_ENV",
    "find_best_checkpoint",
    "load_weights",
    "normalize_ckpt_tag",
    "resolve_adapter_checkpoint",
    "resolve_run_checkpoint",
]

CHECKPOINT_DIR_ENV = "CHECKPOINT_DIR"

_VAL_LOSS_TOKEN = re.compile(r"val_loss=(\d+(?:\.\d+)?)")


def normalize_ckpt_tag(ckpt: str | None, *, default: str = "last") -> str:
    """Short tag for reports: ``last``, ``best``, or a filename stem."""
    if ckpt is None or ckpt.strip() == "":
        return default
    raw = ckpt.strip()
    if raw in ("last", "last.ckpt"):
        return "last"
    if raw in ("best", "best.ckpt"):
        return "best"
    return Path(raw).stem


def _filename_for(ckpt: str | None, *, default_file: str = "last.ckpt") -> str:
    """Concrete filename or the ``best`` sentinel consumed by the resolver."""
    if ckpt is None or ckpt.strip() == "":
        return default_file
    raw = ckpt.strip()
    if raw in ("last", "last.ckpt"):
        return "last.ckpt"
    if raw in ("best", "best.ckpt"):
        return "best"
    return raw


def find_best_checkpoint(directory: Path) -> Path:
    """Pick the top-k write with the lowest ``val_loss`` encoded in its name."""
    if not directory.is_dir():
        raise FileNotFoundError(f"checkpoint directory not found: {directory}")
    candidates = sorted(directory.glob("*.ckpt"))
    if not candidates:
        raise FileNotFoundError(f"no checkpoint in {directory}")

    scored: list[tuple[float, Path]] = []
    for path in candidates:
        token = _VAL_LOSS_TOKEN.search(path.name)
        if token is not None:
            scored.append((float(token.group(1)), path))
    if scored:
        best = min(scored, key=lambda item: item[0])[1]
        logger.info("best top-k checkpoint: %s", best.name)
        return best

    others = [path for path in candidates if path.name not in ("last.ckpt", "last")]
    if not others:
        raise FileNotFoundError(
            f"no top-k checkpoint in {directory} (only last.ckpt present)"
        )
    best = max(others, key=lambda path: path.stat().st_mtime)
    logger.info("best checkpoint by mtime (no val_loss=): %s", best.name)
    return best


def resolve_run_checkpoint(
    run: str | None,
    *,
    outputs: Path,
    env_name: str,
    override: Path | str | None = None,
    filename: str = "last.ckpt",
) -> Path:
    """Locate a checkpoint file for one trained run."""
    if override is not None:
        return _require_file(Path(override))
    env = os.environ.get(env_name)
    if env:
        return _require_file(Path(env), env_name)
    if run is None:
        raise ValueError(f"neither run nor {env_name} names a checkpoint")

    directories = []
    runs_root = os.environ.get("SHARED_RUNS_ROOT")
    if runs_root:
        directories.append(Path(runs_root) / run / "checkpoints")
    directories.append(outputs / "runs" / run / "checkpoints")

    want_best = filename in ("best", "best.ckpt")
    for directory in directories:
        if want_best:
            if directory.is_dir():
                return find_best_checkpoint(directory)
            continue
        path = directory / filename
        if path.is_file():
            return path

    tried = ", ".join(str(path) for path in directories)
    raise FileNotFoundError(
        f"checkpoint not found for run={run!r} filename={filename!r}; tried: {tried}"
    )


def resolve_adapter_checkpoint(
    run: str | None,
    *,
    outputs: Path,
    env_name: str,
    override: Path | str | None = None,
    ckpt: str | None = None,
    default_file: str = "last.ckpt",
    checkpoint_dir: Path | str | None = None,
) -> tuple[Path, str]:
    """Resolve a checkpoint path and the short tag written into the report."""
    filename = _filename_for(ckpt, default_file=default_file)
    directory = checkpoint_dir or os.environ.get(CHECKPOINT_DIR_ENV)
    if override is None and directory is not None:
        path = _resolve_in_directory(Path(directory), filename)
    else:
        path = resolve_run_checkpoint(
            run,
            outputs=outputs,
            env_name=env_name,
            override=override,
            filename=filename,
        )
    tag = _checkpoint_tag(ckpt, override=override, default_file=default_file)
    return path, tag


def _resolve_in_directory(directory: Path, filename: str) -> Path:
    if filename in ("best", "best.ckpt"):
        return find_best_checkpoint(directory)
    return _require_file(directory / filename, CHECKPOINT_DIR_ENV)


def _checkpoint_tag(
    ckpt: str | None,
    *,
    override: Path | str | None,
    default_file: str,
) -> str:
    """Short report tag: the filename when a file was named, else the selector."""
    raw = "" if ckpt is None else ckpt.strip()
    if override is not None and raw in ("", "last", "last.ckpt"):
        return normalize_ckpt_tag(Path(override).name)
    return normalize_ckpt_tag(ckpt, default=normalize_ckpt_tag(default_file))


def _require_file(path: Path, source: str = "checkpoint") -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{source} not found: {path}")
    return path


def load_weights(module: torch.nn.Module, checkpoint: Path, *, name: str) -> None:
    """Load a Lightning checkpoint into ``module``."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["state_dict"] if "state_dict" in payload else payload
    missing, unexpected = module.load_state_dict(state, strict=False)

    weights = {key for key, _ in module.named_parameters()}
    lost = sorted(weights.intersection(missing))
    if lost:
        raise RuntimeError(
            f"{name}: {checkpoint} carries none of {len(lost)} weights the model "
            f"has, e.g. {lost[:5]}; the checkpoint does not match the model"
        )
    if missing:
        logger.warning(
            "%s: %d missing buffers, e.g. %s", name, len(missing), missing[:10]
        )
    if unexpected:
        logger.warning(
            "%s: %d unexpected keys, e.g. %s", name, len(unexpected), unexpected[:10]
        )
