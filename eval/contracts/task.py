"""Task contract for the evaluation harness."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from eval.contracts.dataset import EvalDataset
from eval.contracts.model import EncoderVLM


@dataclass
class RunConfig:
    """Runtime knobs shared by every task."""

    seed: int = 0
    device: str = "cuda"
    amp: str = "none"
    batch_size: int = 8
    num_workers: int = 4
    limit: int = 0
    folds: int = 5
    min_positives: int = 20
    bootstrap: int = 2000
    seg_epochs: int = 10
    seg_lr: float = 1e-3
    seg_batch: int = 16384
    seg_steps: int = 0
    seg_weight_decay: float = 1e-4
    seg_patience: int = 5
    seg_val_limit: int = 32
    smoke: bool = False
    ckpt: str = "last"
    split: str = "val"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskResult:
    task: str
    model: str
    skipped: bool = False
    reason: str | None = None
    rows: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


class Task(ABC):
    name: str

    @abstractmethod
    def run(
        self,
        model: EncoderVLM,
        dataset: EvalDataset,
        cfg: RunConfig,
    ) -> TaskResult:
        """Evaluate *model* on *dataset*; return aggregate rows for the report."""
