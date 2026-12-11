"""Typed schema for hlip's train config."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from shared.config import SMOKE_BATCHES, ConfigError, contract, from_mapping
from shared.data.crop import CropFgConfig

__all__ = [
    "ConfigError",
    "CropFgConfig",
    "DataConfig",
    "ModelConfig",
    "RunConfig",
    "Size3",
    "TrainConfig",
    "from_mapping",
]

Size3 = tuple[int, int, int]


@dataclass(frozen=True)
class ModelConfig:
    """Which upstream model, and the shared data geometry it is fed."""

    organ_map: str = contract.ORGAN_SET
    variant: str = "clip_vit_base_slice_scan_dualdinotxt2744"
    img_size: Size3 = contract.FOV
    patch_size: Size3 = contract.PATCH

    def __post_init__(self) -> None:
        if any(extent <= 0 for extent in self.img_size):
            raise ConfigError(f"model.img_size={self.img_size} must be positive")
        if any(extent <= 0 for extent in self.patch_size):
            raise ConfigError(f"model.patch_size={self.patch_size} must be positive")
        if not self.variant:
            raise ConfigError("model.variant is empty; name one of upstream's configs")

    @property
    def encoder_size(self) -> Size3:
        """The volume the encoder reads, in upstream's axis order (SI, AP, LR)."""
        lr, ap, si = self.img_size
        return (si, ap, lr)

    @property
    def grid(self) -> Size3:
        """The encoder's token grid, in upstream's axis order (SI, AP, LR)."""
        return tuple(
            extent // patch
            for extent, patch in zip(self.encoder_size, self.patch_size, strict=True)
        )

    @property
    def num_tokens(self) -> int:
        d, h, w = self.grid
        return d * h * w


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation and the Lightning trainer."""

    max_epochs: int = contract.MAX_EPOCHS
    batch_size: int = contract.BATCH_SIZE
    num_workers: int = contract.NUM_WORKERS
    gpus: int = contract.GPUS
    learning_rate: float = 1.0e-5
    min_lr: float = 0.0
    warmup_steps: int = contract.WARMUP_STEPS
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.98)
    eps: float = 1.0e-6
    clip_grad_norm: float = contract.CLIP_GRAD_NORM
    log_every_n_steps: int = contract.LOG_EVERY_N_STEPS
    precision: int | str = contract.PRECISION
    gradient_checkpointing: bool = contract.GRADIENT_CHECKPOINTING
    limit_train_batches: float | int = 1.0
    limit_val_batches: float | int = 1.0
    resume_from: str | None = None

    def as_smoke(self) -> TrainConfig:
        """A one-epoch copy of this schedule over a handful of steps."""

        def cap(asked: float | int) -> float | int:
            return asked if asked < 1 else SMOKE_BATCHES

        return replace(
            self,
            max_epochs=1,
            limit_train_batches=cap(self.limit_train_batches),
            limit_val_batches=cap(self.limit_val_batches),
        )


@dataclass(frozen=True)
class DataConfig:
    """Where the cohort lives."""

    manifest_dir: Path | None = None
    cache_dir: str | None = None
    pad_to_roi: bool = False
    augment: bool = True
    crop_fg: CropFgConfig = field(default_factory=contract.crop_fg)
    flip_prob: float = contract.FLIP_PROB
    seed: int = contract.SEED


@dataclass(frozen=True)
class RunConfig:
    """A complete run: the four top-level YAML sections, resolved and typed."""

    model: ModelConfig
    training: TrainConfig
    data: DataConfig
    output_dir: Path | None = None

    def replace_training(self, **changes: Any) -> RunConfig:
        """A copy with ``training`` fields replaced."""
        return replace(self, training=replace(self.training, **changes))
