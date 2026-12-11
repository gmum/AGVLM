"""Typed schema for fvlm's train config."""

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

READOUT_HEADS = 4

TAP_FRACTIONS = (0.25, 0.5, 0.75)


@dataclass(frozen=True)
class ModelConfig:
    """The ViT trunk, the organ readout over its feature levels, and the text tower."""

    organ_map: str = contract.ORGAN_SET

    img_size: Size3 = contract.FOV
    patch_size: Size3 = contract.PATCH
    encoder_depth: int = 12
    encoder_embed_dim: int = 768
    encoder_mlp_dim: int = 3072
    encoder_heads: int = 12
    encoder_dropout: float = 0.1
    qkv_bias: bool = True

    embed_dim: int = 256
    max_txt_len: int = 384
    text_encoder_name: str = "microsoft/BiomedVLP-CXR-BERT-specialized"
    mae_checkpoint: str | None = None
    learnable_temperature: bool = True

    def __post_init__(self) -> None:
        for axis, (extent, patch) in enumerate(
            zip(self.img_size, self.patch_size, strict=True)
        ):
            if extent < patch:
                raise ConfigError(
                    f"model.img_size[{axis}]={extent} must be at least "
                    f"model.patch_size[{axis}]={patch}"
                )
        if self.encoder_embed_dim % self.encoder_heads:
            raise ConfigError(
                f"model.encoder_embed_dim={self.encoder_embed_dim} must be "
                f"divisible by model.encoder_heads={self.encoder_heads}"
            )
        if self.encoder_depth < 2:
            raise ConfigError(
                f"model.encoder_depth={self.encoder_depth} leaves no blocks to tap"
            )
        if self.embed_dim <= 0 or self.max_txt_len <= 0:
            raise ConfigError("model.embed_dim and model.max_txt_len must be positive")

    @property
    def grid(self) -> Size3:
        """Token grid ``img_size // patch_size``, the shape the pos-embed holds."""
        return tuple(  # type: ignore[return-value]
            extent // patch
            for extent, patch in zip(self.img_size, self.patch_size, strict=True)
        )

    @property
    def num_tokens(self) -> int:
        d, h, w = self.grid
        return d * h * w

    @property
    def tap_blocks(self) -> tuple[int, ...]:
        """Block indices the readout reads features from, plus the final norm."""
        return tuple(sorted({int(f * self.encoder_depth) for f in TAP_FRACTIONS}))


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation and the Lightning trainer."""

    max_epochs: int = contract.MAX_EPOCHS
    batch_size: int = contract.BATCH_SIZE
    num_workers: int = contract.NUM_WORKERS
    gpus: int = contract.GPUS
    learning_rate: float = contract.LEARNING_RATE
    min_lr: float = contract.MIN_LR
    warmup_steps: int = contract.WARMUP_STEPS
    weight_decay: float = contract.WEIGHT_DECAY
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
