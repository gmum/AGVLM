"""Typed schema for spectre's train config."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from shared.config import SMOKE_BATCHES, ConfigError, contract, from_mapping
from shared.data.crop import CropFgConfig

from ..geometry import window_grid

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
    """Upstream SigLIP recipe knobs, plus the shared-stem crop cap."""

    organ_map: str = contract.ORGAN_SET
    architecture: str = "vit_large_patch16_128"
    img_size: Size3 = contract.FOV
    crop_size: Size3 = contract.WINDOW
    patch_size: Size3 = contract.PATCH
    pretrained_weights: str | None = None
    backbone_layer_scale_init_value: float = 0.1
    combiner_layer_scale_init_value: float = 1.0
    use_feature_comb: bool = True
    feature_comb_embed_dim: int = 1080
    feature_comb_num_layers: int = 4
    feature_comb_num_heads: int = 12
    text_tokenizer: str = "Qwen/Qwen3-Embedding-0.6B"
    text_encoder_weights: str | None = None
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_keywords: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    )
    projection_dim: int = 512
    max_txt_len: int = 1024
    learnable_t: bool = True
    learnable_b: bool = True
    init_t: float = 2.3026
    init_b: float = -10.0
    normalize: bool = True
    drop_prob: float = 0.3

    def __post_init__(self) -> None:
        if any(extent <= 0 for extent in self.img_size):
            raise ConfigError(f"model.img_size={self.img_size} must be positive")
        if any(extent <= 0 for extent in self.crop_size):
            raise ConfigError(f"model.crop_size={self.crop_size} must be positive")
        if any(extent <= 0 for extent in self.patch_size):
            raise ConfigError(f"model.patch_size={self.patch_size} must be positive")
        if not self.architecture:
            raise ConfigError("model.architecture is empty")
        if any(
            extent % window
            for extent, window in zip(self.img_size, self.crop_size, strict=True)
        ):
            raise ConfigError(
                f"model.img_size={self.img_size} does not tile with "
                f"model.crop_size={self.crop_size}; the grid "
                f"{self.image_grid_size} would leave a partial window"
            )
        if any(
            window < patch or window % patch
            for window, patch in zip(self.crop_size, self.patch_size, strict=True)
        ):
            raise ConfigError(
                f"model.crop_size={self.crop_size} must be a whole multiple of "
                f"model.patch_size={self.patch_size}; a partial token would be "
                "dropped by the patch embedding"
            )

    @property
    def image_grid_size(self) -> Size3:
        return window_grid(self.img_size, self.crop_size)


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
    betas: tuple[float, float] = contract.BETAS
    llrd_factor: float = 1.0
    log_every_n_steps: int = contract.LOG_EVERY_N_STEPS
    precision: int | str = contract.PRECISION
    gradient_checkpointing: bool = contract.GRADIENT_CHECKPOINTING
    freeze_backbone_epochs: int = 0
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
            freeze_backbone_epochs=0,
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
