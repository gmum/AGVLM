"""Configuration loading and path resolution for ag-vlm-v3."""

from .loader import apply_overrides, load_mapping, load_run_config, print_run_summary
from .paths import (
    CONFIG_ROOT,
    MODEL_ROOT,
    OUTPUTS,
    PLOT_DIR,
    REPO_ROOT,
    SCRATCH,
    resolve,
    resolve_path,
)
from .schema import (
    ConfigError,
    DataConfig,
    ModelConfig,
    RunConfigV3,
    SegDecoderConfig,
    TrainConfigV3,
    V3ModelExtras,
)

__all__ = [
    "CONFIG_ROOT",
    "MODEL_ROOT",
    "OUTPUTS",
    "PLOT_DIR",
    "REPO_ROOT",
    "SCRATCH",
    "ConfigError",
    "DataConfig",
    "ModelConfig",
    "RunConfigV3",
    "SegDecoderConfig",
    "TrainConfigV3",
    "V3ModelExtras",
    "apply_overrides",
    "load_mapping",
    "load_run_config",
    "print_run_summary",
    "resolve",
    "resolve_path",
]
