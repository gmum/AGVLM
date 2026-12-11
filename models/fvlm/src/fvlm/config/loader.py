"""Loading, merging and overriding fvlm train configs."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from shared.config import ConfigError

from .paths import CONFIG_ROOT, resolve_path
from .schema import DataConfig, ModelConfig, RunConfig, TrainConfig, from_mapping

__all__ = [
    "apply_overrides",
    "load_mapping",
    "load_run_config",
    "main",
    "print_run_summary",
]

SECTIONS = ("model", "training", "data", "output")
EXTENDS_KEY = "extends"
MAX_EXTENDS_DEPTH = 8


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ConfigError(f"config must be a mapping: {path}")
    return payload


def _merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge; ``overlay`` wins for scalars and lists."""
    merged = dict(base)
    for key, value in overlay.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _merge(current, value)
        else:
            merged[key] = value
    return merged


def _locate(path: str | Path) -> Path:
    """Resolve a config path."""
    resolved = resolve_path(str(path))
    if resolved.is_absolute():
        return resolved
    if resolved.is_file():
        return resolved.resolve()
    candidate = (CONFIG_ROOT / resolved).resolve()
    return candidate if candidate.is_file() else resolved


def load_mapping(
    path: str | Path,
    _seen: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Read one YAML config, resolving ``extends:`` into a flat section map."""
    resolved = _locate(path)
    if resolved in _seen:
        chain = " -> ".join(str(p) for p in (*_seen, resolved))
        raise ConfigError(f"circular 'extends' chain: {chain}")
    if len(_seen) >= MAX_EXTENDS_DEPTH:
        raise ConfigError(
            f"'extends' nested deeper than {MAX_EXTENDS_DEPTH}: {resolved}"
        )

    payload = _read_yaml(resolved)
    parent = payload.pop(EXTENDS_KEY, None)
    if parent is None:
        return payload

    parents = parent if isinstance(parent, list) else [parent]
    merged: dict[str, Any] = {}
    for entry in parents:
        overlay = load_mapping(entry, _seen=(*_seen, resolved))
        merged = _merge(merged, overlay)
    return _merge(merged, payload)


def apply_overrides(
    config: dict[str, Any], overrides: list[str]
) -> dict[str, Any]:
    """Apply ``a.b.c=value`` overrides in place."""
    for item in overrides:
        if "=" not in item:
            raise ConfigError(
                f"override must be key=value, got {item!r} "
                f"(e.g. training.gpus=2)"
            )
        key, raw = item.split("=", 1)
        try:
            value: Any = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        node[parts[-1]] = value
    return config


def load_run_config(
    path: str | Path,
    overrides: list[str] | None = None,
    smoke: bool = False,
) -> RunConfig:
    """Build a validated :class:`RunConfig` from YAML plus CLI overrides."""
    raw = load_mapping(path)
    if smoke:
        training = from_mapping(TrainConfig, raw.get("training", {}), where="training")
        raw["training"] = asdict(training.as_smoke())
    if overrides:
        raw = apply_overrides(raw, overrides)

    unknown = sorted(set(raw) - set(SECTIONS) - {EXTENDS_KEY})
    if unknown:
        raise ConfigError(
            f"unknown top-level section(s) {unknown} in {path}; "
            f"valid sections: {list(SECTIONS)}"
        )

    model = from_mapping(ModelConfig, raw.get("model", {}), where="model")
    training = from_mapping(
        TrainConfig, raw.get("training", {}), where="training"
    )
    data = from_mapping(DataConfig, raw.get("data", {}), where="data")

    output = raw.get("output") or {}
    if not isinstance(output, dict):
        raise ConfigError(f"output: expected a mapping, got {output!r}")
    output_dir = output.get("dir")

    return RunConfig(
        model=model,
        training=training,
        data=data,
        output_dir=resolve_path(output_dir) if output_dir else None,
    )


def print_run_summary(run: RunConfig) -> None:
    """Log the resolved config in the shape the logs are read in."""
    model, training = run.model, run.training
    print(
        f"[CFG] organ_map={model.organ_map} "
        f"img_size={list(model.img_size)} patch_size={list(model.patch_size)} "
        f"grid={list(model.grid)} num_tokens={model.num_tokens} "
        f"depth={model.encoder_depth} dim={model.encoder_embed_dim} "
        f"heads={model.encoder_heads} taps={list(model.tap_blocks)} "
        f"embed_dim={model.embed_dim}",
        flush=True,
    )
    print(
        f"[CFG] lr={training.learning_rate} min_lr={training.min_lr} "
        f"wd={training.weight_decay} warmup={training.warmup_steps} "
        f"clip={training.clip_grad_norm} max_epochs={training.max_epochs} "
        f"precision={training.precision} "
        f"learnable_temperature={model.learnable_temperature}",
        flush=True,
    )
    print(
        f"[CFG] batch_size={training.batch_size} num_workers={training.num_workers} "
        f"gpus={training.gpus} precision={training.precision} "
        f"max_epochs={training.max_epochs} "
        f"gradient_checkpointing={training.gradient_checkpointing} "
        f"(per-GPU batch on rank; negatives per organ = batch_size x gpus)",
        flush=True,
    )


def main() -> None:
    """Validate a train config and print what it resolves to."""
    parser = argparse.ArgumentParser(
        prog="python -m fvlm.config",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", required=True, help="train config YAML")
    parser.add_argument(
        "--options",
        nargs="*",
        default=[],
        help="dotlist overrides, e.g. training.gpus=2 output.dir=/tmp/run",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="apply the smoke-run capping"
    )
    args = parser.parse_args()

    run = load_run_config(args.config, args.options, smoke=args.smoke)
    print_run_summary(run)
    print(f"[CFG] data.manifest_dir={run.data.manifest_dir}")
    print(f"[CFG] output.dir={run.output_dir}")
    print("[CFG] config OK")


if __name__ == "__main__":
    main()
