"""Train config: typed schema, loader, and path helpers."""

from .loader import (
    apply_overrides,
    load_mapping,
    load_run_config,
    print_run_summary,
)
from .paths import ASSETS, CONFIG_ROOT, MODEL_ROOT, OUTPUTS, resolve_path
from .schema import (
    ConfigError,
    CropFgConfig,
    DataConfig,
    ModelConfig,
    RunConfig,
    TrainConfig,
)

__all__ = [
    "ASSETS",
    "CONFIG_ROOT",
    "MODEL_ROOT",
    "OUTPUTS",
    "ConfigError",
    "CropFgConfig",
    "DataConfig",
    "ModelConfig",
    "RunConfig",
    "TrainConfig",
    "apply_overrides",
    "load_mapping",
    "load_run_config",
    "print_run_summary",
    "resolve_path",
]
