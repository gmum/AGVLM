"""Typed schema for merlin's train config."""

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

MERLIN_ROI: Size3 = (224, 224, 320)


@dataclass(frozen=True)
class ModelConfig:
    """Upstream Merlin recipe knobs, plus the shared-stem crop cap."""

    organ_map: str = contract.ORGAN_SET
    img_size: Size3 = contract.FOV
    merlin_size: Size3 = MERLIN_ROI
    text_encoder_name: str = "yikuan8/Clinical-Longformer"
    max_txt_len: int = 1024
    init_logit_scale: float = 1.0
    split_reports: bool = True
    split_every_other_batch: bool = True
    ehr_loss_weight: float = 0.0
    num_phenotypes: int = 1692

    def __post_init__(self) -> None:
        if any(extent <= 0 for extent in self.img_size):
            raise ConfigError(f"model.img_size={self.img_size} must be positive")
        if any(extent <= 0 for extent in self.merlin_size):
            raise ConfigError(f"model.merlin_size={self.merlin_size} must be positive")
        if self.max_txt_len <= 0:
            raise ConfigError("model.max_txt_len must be positive")
        if self.ehr_loss_weight < 0:
            raise ConfigError("model.ehr_loss_weight must be non-negative")
        if self.num_phenotypes <= 0:
            raise ConfigError("model.num_phenotypes must be positive")

    @property
    def merlin_size_dhw(self) -> Size3:
        """``merlin_size`` in the stem's axis order, in the stem axis order."""
        return self.merlin_size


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
    betas: tuple[float, float] = contract.BETAS
    log_every_n_steps: int = contract.LOG_EVERY_N_STEPS
    precision: int | str = contract.PRECISION
    gradient_checkpointing: bool = contract.GRADIENT_CHECKPOINTING
    clip_grad_norm: float = contract.CLIP_GRAD_NORM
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
