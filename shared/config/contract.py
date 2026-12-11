"""The active benchmark contract, loaded from configs/contracts/<name>.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..data.crop import CropFgConfig
from ..paths import CONTRACT_DIR, CONTRACT_FILE
from . import ConfigError, from_mapping

Size3 = tuple[int, int, int]


@dataclass(frozen=True)
class Contract:
    """One contract: geometry, organ vocabulary and the shared schedule."""

    name: str
    fov: Size3
    patch: Size3
    token_mm: float
    window: Size3
    crop: CropFgConfig
    global_batch: int
    gpus: int
    seed: int
    flip_prob: float
    max_epochs: int
    learning_rate: float
    min_lr: float
    warmup_steps: int
    weight_decay: float
    betas: tuple[float, float]
    clip_grad_norm: float
    precision: str
    gradient_checkpointing: bool
    num_workers: int
    log_every_n_steps: int

    def __post_init__(self) -> None:
        if self.gpus <= 0:
            raise ConfigError(f"contract {self.name}: gpus must be positive")
        if self.global_batch <= 0:
            raise ConfigError(
                f"contract {self.name}: global_batch must be positive"
            )
        if self.global_batch % self.gpus:
            raise ConfigError(
                f"contract {self.name}: global_batch={self.global_batch} is not "
                f"divisible by gpus={self.gpus}"
            )
        for axis, (extent, patch, window) in enumerate(
            zip(self.fov, self.patch, self.window, strict=True)
        ):
            if extent % patch:
                raise ConfigError(
                    f"contract {self.name}: fov[{axis}]={extent} is not a "
                    f"multiple of patch[{axis}]={patch}"
                )
            if extent % window:
                raise ConfigError(
                    f"contract {self.name}: fov[{axis}]={extent} is not a "
                    f"multiple of window[{axis}]={window}"
                )
        if self.token_mm <= 0:
            raise ConfigError(f"contract {self.name}: token_mm must be positive")
        if not 0.0 <= self.flip_prob <= 1.0:
            raise ConfigError(
                f"contract {self.name}: flip_prob must be in [0, 1]"
            )
        if len(self.betas) != 2:
            raise ConfigError(f"contract {self.name}: betas must have two values")
        if self.crop.margin < 0:
            raise ConfigError(f"contract {self.name}: crop.margin must be non-negative")
        if not self.crop.source_key:
            raise ConfigError(f"contract {self.name}: crop.source_key is empty")
        if not self.crop.organ_set:
            raise ConfigError(f"contract {self.name}: crop.organ_set is empty")

    @property
    def organ_set(self) -> str:
        assert self.crop.organ_set is not None
        return self.crop.organ_set


def _read_yaml(path: Path) -> dict:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise ConfigError(f"cannot read contract {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(payload).__name__}")
    return payload


def load_contract(
    name: str | None = None, path: str | Path | None = None
) -> Contract:
    """Load a named contract, or the file at ``path``."""
    if path is not None:
        contract_path = Path(path)
    else:
        active = name or os.environ.get("SHARED_CONTRACT")
        if not active:
            pointer = _read_yaml(CONTRACT_FILE)
            unknown = sorted(set(pointer) - {"active"})
            if unknown:
                raise ConfigError(f"{CONTRACT_FILE}: unknown key(s) {unknown}")
            active = pointer.get("active")
            if not isinstance(active, str) or not active:
                raise ConfigError(f"{CONTRACT_FILE}: set 'active' to a contract name")
        contract_path = CONTRACT_DIR / f"{active}.yaml"
    payload = _read_yaml(contract_path)
    payload["name"] = contract_path.stem
    return from_mapping(Contract, payload, where=f"contract {contract_path.stem}")


ACTIVE = load_contract()

NAME: str = ACTIVE.name
FOV: Size3 = ACTIVE.fov
PATCH: Size3 = ACTIVE.patch
TOKEN_MM: float = ACTIVE.token_mm
WINDOW: Size3 = ACTIVE.window
ORGAN_SET: str = ACTIVE.organ_set
CROP_MARGIN: int = ACTIVE.crop.margin
GLOBAL_BATCH: int = ACTIVE.global_batch
GPUS: int = ACTIVE.gpus
BATCH_SIZE: int = ACTIVE.global_batch // ACTIVE.gpus
SEED: int = ACTIVE.seed
FLIP_PROB: float = ACTIVE.flip_prob
MAX_EPOCHS: int = ACTIVE.max_epochs
LEARNING_RATE: float = ACTIVE.learning_rate
MIN_LR: float = ACTIVE.min_lr
WARMUP_STEPS: int = ACTIVE.warmup_steps
WEIGHT_DECAY: float = ACTIVE.weight_decay
BETAS: tuple[float, float] = ACTIVE.betas
CLIP_GRAD_NORM: float = ACTIVE.clip_grad_norm
PRECISION: str = ACTIVE.precision
GRADIENT_CHECKPOINTING: bool = ACTIVE.gradient_checkpointing
NUM_WORKERS: int = ACTIVE.num_workers
LOG_EVERY_N_STEPS: int = ACTIVE.log_every_n_steps


def crop_fg() -> CropFgConfig:
    """The crop box every model takes before its own crop."""
    return ACTIVE.crop
