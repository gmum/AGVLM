"""Typed schema for the anatomy-guided train config."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from shared.config import SMOKE_BATCHES, ConfigError, contract, from_mapping
from shared.data.crop import CropFgConfig

from ..encoder.patch_embed import ADAPTIVE_EDGES, ORDERS, token_grid

__all__ = [
    "ARCHES",
    "PARTITION_SOURCES",
    "SCAN_ORDERS",
    "ConfigError",
    "CropFgConfig",
    "DataConfig",
    "ModelConfig",
    "PartitionConfig",
    "RunConfig",
    "SegDecoderConfig",
    "Size3",
    "StemConfig",
    "TrainConfig",
    "from_mapping",
]

Size3 = tuple[int, int, int]

ARCHES = ("anatomy-guided", "anatomy-guided-drop")

PARTITION_SOURCES = ("ground_truth", "predicted")

SCAN_ORDERS = ("anatomical", "raster")


@dataclass(frozen=True)
class SegDecoderConfig:
    """The stem mask head and its supervision."""

    mode: str = "token_level"
    extent: str = "batch"
    decoder_channels: tuple[int, ...] = (256, 128, 64)
    dice_weight: float = 1.0
    dice_smooth: float = 1.0
    ignore_empty: bool = True
    dice_chunk_size: int = 2
    gradient_checkpointing: bool = True
    plot_samples: int = 2

    def __post_init__(self) -> None:
        if self.mode != "token_level":
            raise ConfigError(
                "model.seg_decoder.mode must be 'token_level'; the stem mask "
                f"head is pointwise over the stem grid, got {self.mode!r}"
            )
        if self.extent != "batch":
            raise ConfigError(
                "model.seg_decoder.extent must be 'batch'; the mask head follows "
                f"the padded batch, got {self.extent!r}"
            )
        if self.dice_chunk_size < 1:
            raise ConfigError("model.seg_decoder.dice_chunk_size must be >= 1")
        if self.plot_samples < 0:
            raise ConfigError("model.seg_decoder.plot_samples must be >= 0")


@dataclass(frozen=True)
class StemConfig:
    """The maskless input stem and the token-affinity readout."""

    channels: int = 48
    blocks: int = 2
    head_hidden: int = 128
    use_token_head: bool = True
    token_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.channels <= 0:
            raise ConfigError(f"model.stem.channels={self.channels} must be > 0")
        if self.blocks < 0:
            raise ConfigError(f"model.stem.blocks={self.blocks} must be >= 0")
        if self.head_hidden <= 0:
            raise ConfigError(f"model.stem.head_hidden={self.head_hidden} must be > 0")
        if self.token_weight < 0.0:
            raise ConfigError(
                f"model.stem.token_weight={self.token_weight} must be >= 0"
            )


@dataclass(frozen=True)
class PartitionConfig:
    """The adaptive partition."""

    air_hu: float = -900.0
    small_organs: tuple[str, ...] | None = None
    mask_threshold: float = 0.5
    source: str = "ground_truth"
    uniform_edge: int | None = None

    def __post_init__(self) -> None:
        if self.source not in PARTITION_SOURCES:
            raise ConfigError(
                f"model.partition.source={self.source!r} is not one of "
                f"{list(PARTITION_SOURCES)}"
            )
        if not 0.0 < self.mask_threshold < 1.0:
            raise ConfigError(
                "model.partition.mask_threshold must be in (0, 1), got "
                f"{self.mask_threshold}"
            )
        if self.uniform_edge is not None and self.uniform_edge not in ADAPTIVE_EDGES:
            raise ConfigError(
                "model.partition.uniform_edge must be one of "
                f"{list(ADAPTIVE_EDGES)}, got {self.uniform_edge}"
            )


@dataclass(frozen=True)
class ModelConfig:
    """The adaptive Mamba-2 tower, the stem mask predictor and the readout."""

    arch: str = "anatomy-guided"
    organ_map: str = contract.ORGAN_SET

    img_size: Size3 = contract.FOV
    patch_size: Size3 = (8, 8, 8)
    raster_order: str = "idiomatic"
    scan_order: str = "anatomical"
    mixer: str = "mamba2"
    mamba2_headdim: int = 48

    encoder_depth: int = 18
    encoder_embed_dim: int = 384
    encoder_d_state: int = 128
    encoder_d_conv: int = 4
    encoder_expand: int = 2
    encoder_dropout: float = 0.1

    embed_dim: int = 256
    text_embed_dim: int = 768
    max_txt_len: int = 384
    text_encoder_name: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
    learnable_logit_scale: bool = True
    train_text_projection: bool = False

    seg_decoder: SegDecoderConfig | None = None
    stem: StemConfig | None = None
    partition: PartitionConfig | None = None

    def __post_init__(self) -> None:
        if self.arch not in ARCHES:
            raise ConfigError(f"model.arch={self.arch!r} is not one of {list(ARCHES)}")
        if self.mixer != "mamba2":
            raise ConfigError(
                "model.mixer must be 'mamba2'; this package has no Mamba-1 path"
            )
        if self.raster_order not in ORDERS:
            raise ConfigError(
                f"model.raster_order={self.raster_order!r} is not one of {list(ORDERS)}"
            )
        if self.scan_order not in SCAN_ORDERS:
            raise ConfigError(
                f"model.scan_order={self.scan_order!r} is not one of "
                f"{list(SCAN_ORDERS)}"
            )
        for axis, (extent, patch) in enumerate(
            zip(self.img_size, self.patch_size, strict=True)
        ):
            if extent % patch:
                raise ConfigError(
                    f"model.img_size[{axis}]={extent} is not a multiple of "
                    f"model.patch_size[{axis}]={patch}"
                )
        self._check_mamba2_geometry()

    def _check_mamba2_geometry(self) -> None:
        d_inner = self.encoder_embed_dim * self.encoder_expand
        if d_inner % self.mamba2_headdim:
            raise ConfigError(
                f"model.mamba2_headdim={self.mamba2_headdim} must divide "
                f"encoder_embed_dim * encoder_expand = {d_inner}"
            )
        nheads = d_inner // self.mamba2_headdim
        d_in_proj = 2 * d_inner + 2 * self.encoder_d_state + nheads
        if d_in_proj % 8:
            raise ConfigError(
                f"model.mixer=mamba2 needs d_in_proj={d_in_proj} to be a "
                f"multiple of 8 (nheads={nheads})"
            )

    @property
    def grid(self) -> Size3:
        return token_grid(self.img_size, self.patch_size)

    @property
    def num_tokens(self) -> int:
        d, h, w = self.grid
        return d * h * w


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation and the Lightning trainer."""

    max_epochs: int = 20
    batch_size: int = 12
    num_workers: int = 8
    gpus: int = 2
    seed: int = contract.SEED
    learning_rate: float = 1e-4
    min_lr: float = 1e-6
    warmup_steps: int = 1000
    weight_decay: float = 0.05
    log_every_n_steps: int = 50
    precision: int | str = "bf16-mixed"
    gradient_checkpointing: bool = True
    limit_train_batches: float | int = 1.0
    limit_val_batches: float | int = 1.0
    resume_from: str | None = None

    def as_smoke(self) -> TrainConfig:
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
    """Where the cohort lives and how it is preprocessed."""

    manifest_dir: Path | None = None
    cache_dir: str | None = None
    pad_to_roi: bool = False
    crop_fg: CropFgConfig = field(default_factory=contract.crop_fg)
    flip_prob: float = contract.FLIP_PROB


@dataclass(frozen=True)
class RunConfig:
    model: ModelConfig
    training: TrainConfig
    data: DataConfig
    output_dir: Path | None = None
