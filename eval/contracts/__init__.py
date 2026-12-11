"""Harness contracts: model, dataset, task."""

from __future__ import annotations

from eval.contracts.dataset import EvalDataset, StudySample
from eval.contracts.model import (
    CAP_ORGAN,
    CAP_SCAN,
    CAP_TEXT,
    CAP_TOKENS,
    EncoderVLM,
    OrganFeatures,
    PreprocessedBatch,
    ScanFeatures,
    TokenFeatures,
    VisionFeatures,
    organ_presence,
)
from eval.contracts.task import RunConfig, Task, TaskResult

__all__ = [
    "CAP_ORGAN",
    "CAP_SCAN",
    "CAP_TEXT",
    "CAP_TOKENS",
    "EncoderVLM",
    "EvalDataset",
    "OrganFeatures",
    "PreprocessedBatch",
    "RunConfig",
    "ScanFeatures",
    "StudySample",
    "Task",
    "TaskResult",
    "TokenFeatures",
    "VisionFeatures",
    "organ_presence",
]
