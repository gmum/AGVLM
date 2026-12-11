"""Standalone trainer callbacks."""

from __future__ import annotations

from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback

__all__ = ["ExtendCosineSchedule", "SaveLast"]


class SaveLast(Callback):
    """Rewrite ``last.ckpt`` at the end of every training epoch."""

    def __init__(self, filepath: Path) -> None:
        super().__init__()
        self.filepath = filepath

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.filepath.parent.mkdir(parents=True, exist_ok=True)

    def on_train_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        trainer.save_checkpoint(str(self.filepath))


class ExtendCosineSchedule(Callback):
    """Re-derive the cosine's ``T_max`` from the run that started."""

    def __init__(self, warmup_steps: int) -> None:
        super().__init__()
        self.warmup_steps = max(int(warmup_steps), 0)

    def on_train_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        configs = getattr(trainer, "lr_scheduler_configs", None) or []
        if not configs:
            return
        scheduler = configs[0].scheduler
        cosine = getattr(scheduler, "_schedulers", [scheduler])[-1]
        if not hasattr(cosine, "T_max"):
            return
        total = getattr(trainer, "estimated_stepping_batches", None)
        if total is None:
            return
        cosine.T_max = max(int(total) - self.warmup_steps, 1)
        if getattr(trainer, "global_rank", 0) == 0:
            print(
                f"[LR] cosine T_max={cosine.T_max} "
                f"(total={int(total)} warmup={self.warmup_steps})",
                flush=True,
            )
