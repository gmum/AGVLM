"""Model configuration and path resolution."""

from .paths import REPO_ROOT, SCRATCH, resolve, resolve_path
from .schema import (
    ARCHES,
    ConfigError,
    CropFgConfig,
    DataConfig,
    ModelConfig,
    PartitionConfig,
    RunConfig,
    SegDecoderConfig,
    StemConfig,
    TrainConfig,
)

__all__ = [
    "ARCHES",
    "REPO_ROOT",
    "SCRATCH",
    "ConfigError",
    "CropFgConfig",
    "DataConfig",
    "ModelConfig",
    "PartitionConfig",
    "RunConfig",
    "SegDecoderConfig",
    "StemConfig",
    "TrainConfig",
    "resolve",
    "resolve_path",
]
