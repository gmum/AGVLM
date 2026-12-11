"""Typed schema for the ag-vlm-v3 train config."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from anatomy_guided.config.schema import DataConfig, ModelConfig, SegDecoderConfig
from shared.config import SMOKE_BATCHES, ConfigError, from_mapping

__all__ = [
    "ConfigError",
    "DataConfig",
    "ModelConfig",
    "RunConfigV3",
    "SegDecoderConfig",
    "TrainConfigV3",
    "V3ModelExtras",
    "from_mapping",
]

Size3 = tuple[int, int, int]


@dataclass(frozen=True)
class V3ModelExtras:
    """The v3 additions around the stable anatomy-guided core."""

    text_tower_trainable_layers: int = 0
    text_tower_train_layer_norms: bool = True
    text_tower_lr: float = 1e-6
    organ_order_file: str | None = None
    predicted_after_epoch: int | None = 25
    max_predicted_tokens_per_study: int | None = 40000
    drop_empty_report: bool = True
    drop_background: bool = True

    def __post_init__(self) -> None:
        if self.text_tower_trainable_layers < 0:
            raise ConfigError("model.text_tower_trainable_layers must be >= 0")
        if self.text_tower_lr <= 0.0:
            raise ConfigError("model.text_tower_lr must be > 0")
        if self.predicted_after_epoch is not None and self.predicted_after_epoch < 0:
            raise ConfigError("model.predicted_after_epoch must be >= 0 or null")
        if (
            self.max_predicted_tokens_per_study is not None
            and self.max_predicted_tokens_per_study <= 0
        ):
            raise ConfigError(
                "model.max_predicted_tokens_per_study must be > 0 or null"
            )


@dataclass(frozen=True)
class TrainConfigV3:
    """Optimisation and the Lightning trainer, with the v3 optimizer choices."""

    max_epochs: int = 40
    batch_size: int = 20
    num_workers: int = 8
    gpus: int = 2
    seed: int = 0
    learning_rate: float = 1e-4
    min_lr: float = 1e-6
    warmup_steps: int = 1000
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    clip_grad_norm: float = 1.0
    accumulate_grad_batches: int = 1
    log_every_n_steps: int = 50
    precision: int | str = "bf16-mixed"
    gradient_checkpointing: bool = True
    limit_train_batches: float | int = 1.0
    limit_val_batches: float | int = 1.0
    resume_from: str | None = None

    def __post_init__(self) -> None:
        if self.accumulate_grad_batches < 1:
            raise ConfigError("training.accumulate_grad_batches must be >= 1")

    def as_smoke(self) -> TrainConfigV3:
        def cap(asked: float | int) -> float | int:
            return asked if asked < 1 else SMOKE_BATCHES

        return replace(
            self,
            max_epochs=1,
            limit_train_batches=cap(self.limit_train_batches),
            limit_val_batches=cap(self.limit_val_batches),
        )


@dataclass(frozen=True)
class RunConfigV3:
    model: ModelConfig
    extras: V3ModelExtras
    training: TrainConfigV3
    data: DataConfig
    output_dir: Path | None = None
