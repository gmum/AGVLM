"""Load, merge and override ag-vlm-v3 train configs."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from .paths import CONFIG_ROOT, resolve_path
from .schema import (
    ConfigError,
    DataConfig,
    ModelConfig,
    RunConfigV3,
    TrainConfigV3,
    V3ModelExtras,
    from_mapping,
)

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

V3_MODEL_KEYS = frozenset(
    {
        "text_tower_trainable_layers",
        "text_tower_train_layer_norms",
        "text_tower_lr",
        "organ_order_file",
        "predicted_after_epoch",
        "max_predicted_tokens_per_study",
        "drop_empty_report",
        "drop_background",
    }
)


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
    merged = dict(base)
    for key, value in overlay.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _merge(current, value)
        else:
            merged[key] = value
    return merged


def _locate(path: str | Path) -> Path:
    resolved = resolve_path(str(path))
    if resolved.is_absolute():
        return resolved
    if resolved.is_file():
        return resolved.resolve()
    candidate = (CONFIG_ROOT / resolved).resolve()
    return candidate if candidate.is_file() else resolved


def load_mapping(path: str | Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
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


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    for item in overrides:
        if "=" not in item:
            raise ConfigError(
                f"override must be key=value, got {item!r} (e.g. training.gpus=2)"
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


def _split_model(raw: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    model = dict(raw)
    extras = {key: model.pop(key) for key in list(model) if key in V3_MODEL_KEYS}

    partition = model.get("partition")
    if isinstance(partition, dict):
        for key in ("predicted_after_epoch", "max_predicted_tokens_per_study"):
            if key in partition:
                extras[key] = partition.pop(key)

    arch = str(model.get("arch", "anatomy-guided-v3"))
    if arch not in ("anatomy-guided-v3", "anatomy-guided-drop"):
        raise ConfigError(
            "model.arch must be 'anatomy-guided-v3' (or the core alias "
            f"'anatomy-guided-drop'), got {arch!r}"
        )
    model["arch"] = "anatomy-guided-drop"
    return model, extras


def load_run_config(
    path: str | Path,
    overrides: list[str] | None = None,
    smoke: bool = False,
) -> RunConfigV3:
    raw = load_mapping(path)
    if smoke:
        training = from_mapping(
            TrainConfigV3, raw.get("training", {}), where="training"
        )
        raw["training"] = asdict(training.as_smoke())
    if overrides:
        raw = apply_overrides(raw, overrides)

    unknown = sorted(set(raw) - set(SECTIONS) - {EXTENDS_KEY})
    if unknown:
        raise ConfigError(
            f"unknown top-level section(s) {unknown} in {path}; "
            f"valid sections: {list(SECTIONS)}"
        )

    core_model, extras_raw = _split_model(dict(raw.get("model", {})))
    model = from_mapping(ModelConfig, core_model, where="model")
    extras = from_mapping(V3ModelExtras, extras_raw, where="model")
    training = from_mapping(
        TrainConfigV3, raw.get("training", {}), where="training"
    )
    data = from_mapping(DataConfig, raw.get("data", {}), where="data")

    output = raw.get("output") or {}
    if not isinstance(output, dict):
        raise ConfigError(f"output: expected a mapping, got {output!r}")
    output_dir = output.get("dir")

    return RunConfigV3(
        model=model,
        extras=extras,
        training=training,
        data=data,
        output_dir=resolve_path(output_dir) if output_dir else None,
    )


def print_run_summary(run: RunConfigV3) -> None:
    model, extras, training = run.model, run.extras, run.training
    print(
        f"[CFG] arch=anatomy-guided-v3 organ_map={model.organ_map} "
        f"img_size={list(model.img_size)} patch_size={list(model.patch_size)} "
        f"mixer={model.mixer} embed_dim={model.embed_dim} "
        f"encoder_dim={model.encoder_embed_dim} depth={model.encoder_depth} "
        f"stem={model.stem.channels if model.stem else 0}x"
        f"{model.stem.blocks if model.stem else 0}",
        flush=True,
    )
    print(
        f"[CFG] schedule_gt_until={extras.predicted_after_epoch} "
        f"predicted_token_cap={extras.max_predicted_tokens_per_study} "
        f"text_layers={extras.text_tower_trainable_layers} "
        f"text_ln={extras.text_tower_train_layer_norms}",
        flush=True,
    )
    print(
        f"[CFG] batch_size={training.batch_size} "
        f"accumulate={training.accumulate_grad_batches} "
        f"num_workers={training.num_workers} "
        f"gpus={training.gpus} seed={training.seed} precision={training.precision} "
        f"max_epochs={training.max_epochs} lr={training.learning_rate} "
        f"warmup={training.warmup_steps} wd={training.weight_decay} "
        f"betas={list(training.betas)} clip={training.clip_grad_norm}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ag_vlm_v3.config",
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
