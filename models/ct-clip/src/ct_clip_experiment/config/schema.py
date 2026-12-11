"""Typed schema for ct-clip's train config."""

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
    "Size2",
    "Size3",
    "TrainConfig",
    "from_mapping",
]

Size2 = tuple[int, int]
Size3 = tuple[int, int, int]


@dataclass(frozen=True)
class ModelConfig:
    """Upstream CT-CLIP recipe knobs, plus the shared-stem geometry."""

    organ_map: str = contract.ORGAN_SET
    img_size: Size3 = contract.FOV
    patch_size: Size3 = contract.PATCH
    text_encoder_name: str = "microsoft/BiomedVLP-CXR-BERT-specialized"
    max_txt_len: int = 512
    text_dim: int = 768
    latent_dim: int = 512
    visual_dim: int = 512
    spatial_depth: int = 4
    temporal_depth: int = 4
    dim_head: int = 32
    heads: int = 8
    codebook_size: int = 8192
    temperature_init: float = 1.0

    def __post_init__(self) -> None:
        if any(extent <= 0 for extent in self.img_size):
            raise ConfigError(f"model.img_size={self.img_size} must be positive")
        if any(extent <= 0 for extent in self.patch_size):
            raise ConfigError(f"model.patch_size={self.patch_size} must be positive")
        if any(
            extent % patch
            for extent, patch in zip(self.img_size, self.patch_size, strict=True)
        ):
            raise ConfigError(
                f"model.img_size={self.img_size} is not a whole multiple of "
                f"model.patch_size={self.patch_size}; a partial token would be "
                "dropped by the patch embedding"
            )
        for name in ("max_txt_len", "text_dim", "latent_dim", "visual_dim"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"model.{name} must be positive")
        for name in ("spatial_depth", "temporal_depth", "dim_head", "heads"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"model.{name} must be positive")
        if self.codebook_size <= 0:
            raise ConfigError("model.codebook_size must be positive")
        if self.temperature_init <= 0:
            raise ConfigError("model.temperature_init must be positive")

    @property
    def image_size(self) -> Size2:
        """CT-ViT's spatial size, in the stem's (LR, AP) order."""
        return (self.img_size[0], self.img_size[1])

    @property
    def spatial_patch_size(self) -> Size2:
        """CT-ViT's spatial patch, in the same (LR, AP) order."""
        return (self.patch_size[0], self.patch_size[1])

    @property
    def temporal_patch_size(self) -> int:
        return self.patch_size[2]

    @property
    def visual_grid(self) -> Size2:
        """Spatial token grid, (LR, AP)."""
        return (
            self.img_size[0] // self.patch_size[0],
            self.img_size[1] // self.patch_size[1],
        )

    @property
    def image_tokens(self) -> int:
        """Tokens after the axial mean: one spatial grid, not the full video."""
        return self.visual_grid[0] * self.visual_grid[1]

    @property
    def dim_image(self) -> int:
        """The flattened image embedding upstream's visual head consumes."""
        return self.image_tokens * self.visual_dim


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation and the Lightning trainer."""

    max_epochs: int = contract.MAX_EPOCHS
    batch_size: int = contract.BATCH_SIZE
    num_workers: int = contract.NUM_WORKERS
    gpus: int = contract.GPUS
    learning_rate: float = 1.25e-6
    min_lr: float = 0.0
    warmup_steps: int = contract.WARMUP_STEPS
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.99)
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
    augment: bool = False
    crop_fg: CropFgConfig = field(default_factory=contract.crop_fg)
    flip_prob: float = 0.0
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
