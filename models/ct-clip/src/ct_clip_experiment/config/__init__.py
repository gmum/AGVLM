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
    Size3,
    TrainConfig,
    from_mapping,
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
    "Size3",
    "TrainConfig",
    "apply_overrides",
    "from_mapping",
    "load_mapping",
    "load_run_config",
    "print_run_summary",
    "resolve_path",
]
