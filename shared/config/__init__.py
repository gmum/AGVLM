"""Turning YAML into typed dataclasses, with errors that name the key."""

from __future__ import annotations

import types
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

__all__ = [
    "SMOKE_BATCHES",
    "ConfigError",
    "boolean",
    "from_mapping",
    "int3",
    "int_tuple",
]

SMOKE_BATCHES = 4

TRUE_WORDS = {"off", "false", "none", "null", "no"}
FALSE_WORDS = {"true", "false"}


class ConfigError(ValueError):
    """Raised for any malformed or unknown configuration entry."""


def int3(values: Any) -> tuple[int, int, int]:
    """Coerce a YAML/CLI triple to a validated 3-tuple of positive ints."""
    if isinstance(values, (str, bytes, int)):
        raise ConfigError(f"expected a 3-element list, got {values!r}")
    triple = tuple(int(v) for v in values)
    if len(triple) != 3:
        raise ConfigError(f"expected 3 values, got {len(triple)}: {values!r}")
    if any(v <= 0 for v in triple):
        raise ConfigError(f"all extents must be positive, got {triple}")
    return triple  # type: ignore[return-value]


def int_tuple(values: Any) -> tuple[int, ...]:
    if isinstance(values, (str, bytes, int)):
        raise ConfigError(f"expected a list of ints, got {values!r}")
    return tuple(int(v) for v in values)


def boolean(value: Any, where: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in TRUE_WORDS:
        return False
    if text in FALSE_WORDS:
        return True
    raise ConfigError(f"{where}: expected true/false, got {value!r}")


def _coerce(value: Any, annotation: Any, where: str) -> Any:
    """Convert a raw YAML value to ``annotation``, or explain why it cannot."""
    if is_dataclass(annotation):
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {value!r}")
        return from_mapping(annotation, value, where=where)

    origin = get_origin(annotation)
    if origin is tuple:
        item = get_args(annotation)[0]
        if item is int:
            return int_tuple(value)
        if item is float:
            return tuple(float(v) for v in value)
        if get_origin(item) is tuple and get_args(item)[0] is int:
            return int3(value)
        return tuple(value)
    if origin in (Union, types.UnionType):
        members = get_args(annotation)
        if type(None) in members:
            if value is None:
                return None
            inner = [m for m in members if m is not type(None)]
            if len(inner) == 1:
                return _coerce(value, inner[0], where)
        return value
    if annotation is float:
        return float(value)
    if annotation is int:
        return int(value)
    if annotation is bool:
        return boolean(value, where)
    if annotation is Path:
        return Path(value)
    return value


def from_mapping(cls: Any, mapping: dict[str, Any] | None, where: str = "") -> Any:
    """Build the dataclass ``cls`` from ``mapping``."""
    mapping = mapping or {}
    prefix = f"{where}." if where else ""
    hints = get_type_hints(cls)
    known = {f.name: hints[f.name] for f in fields(cls)}
    unknown = sorted(set(mapping) - set(known))
    if unknown:
        raise ConfigError(
            f"unknown config key(s) {unknown} in section "
            f"'{where or 'root'}'. Valid keys: {sorted(known)}"
        )
    kwargs = {
        name: _coerce(mapping[name], annotation, prefix + name)
        for name, annotation in known.items()
        if name in mapping
    }
    try:
        return cls(**kwargs)
    except ConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where or 'root'}: {exc}") from exc

