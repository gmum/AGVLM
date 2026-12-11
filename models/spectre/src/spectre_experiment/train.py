"""Training entry point."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy

from shared.data import load_organ_set

from .build import trainable_report
from .callbacks import ExtendCosineSchedule, SaveLast
from .config import RunConfig, load_run_config, print_run_summary
from .config.paths import OUTPUTS
from .data import build_dataloaders
from .vlm import build_vlm

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SUMMARY_METRICS = (
    "train_pos_loss",
    "val_pos_loss",
    "train_neg_loss",
    "val_neg_loss",
    "train_temperature",
    "val_temperature",
    "train_bias",
    "val_bias",
)


class EpochSummary(Callback):
    """One ``[LOG]`` line per epoch, rank 0 only."""

    def on_train_epoch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        self._started = time.perf_counter()

    def on_train_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        if getattr(trainer, "global_rank", 0) != 0:
            return

        metrics = trainer.callback_metrics
        nan = torch.tensor(float("nan"))
        epoch = trainer.current_epoch + 1
        train = metrics.get("train_loss_epoch", metrics.get("train_loss", nan))
        val = metrics.get("val_loss", nan)
        lr = trainer.optimizers[0].param_groups[0]["lr"]
        peak = metrics.get("peak_alloc_gb")
        elapsed = time.perf_counter() - getattr(self, "_started", time.perf_counter())

        extra = ""
        for key in SUMMARY_METRICS:
            value = metrics.get(key)
            if value is not None:
                extra += f" | {key}={float(value):.4g}"
        memory = f" | peak={float(peak):.1f}GiB" if peak is not None else ""

        print(
            f"\n[LOG] Epoch {epoch:03d} | train_loss={float(train):.4f} "
            f"| val_loss={float(val):.4f} | lr={lr:.2e} "
            f"| steps={trainer.global_step} | elapsed={elapsed:.0f}s"
            f"{extra}{memory}\n",
            flush=True,
        )


def build_trainer(run: RunConfig, output_dir: Path) -> pl.Trainer:
    """Assemble the Lightning trainer for a run."""
    training = run.training
    gpus = int(training.gpus)

    callbacks: list[Callback] = [
        ModelCheckpoint(
            dirpath=output_dir / "checkpoints",
            filename="spectre-{epoch:02d}-{val_loss:.4f}",
            monitor="val_loss",
            mode="min",
            save_top_k=3,
        ),
        SaveLast(output_dir / "checkpoints" / "last.ckpt"),
        ExtendCosineSchedule(training.warmup_steps),
        LearningRateMonitor(),
        EpochSummary(),
    ]

    extra: dict[str, object] = {}
    if "gradient_checkpointing" in inspect.signature(pl.Trainer.__init__).parameters:
        extra["gradient_checkpointing"] = bool(training.gradient_checkpointing)

    return pl.Trainer(
        max_epochs=training.max_epochs,
        accelerator="gpu",
        devices=gpus,
        strategy=DDPStrategy(find_unused_parameters=True) if gpus > 1 else "auto",
        callbacks=callbacks,
        limit_train_batches=training.limit_train_batches,
        limit_val_batches=training.limit_val_batches,
        log_every_n_steps=training.log_every_n_steps,
        default_root_dir=str(output_dir),
        precision=training.precision,
        enable_model_summary=False,
        gradient_clip_val=training.clip_grad_norm
        if training.clip_grad_norm > 0
        else None,
        **extra,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m spectre_experiment.train",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", required=True, help="train config YAML")
    parser.add_argument(
        "--options",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="dotlist overrides, e.g. training.gpus=2 output.dir=/path/run",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="one epoch over a few batches (see TrainConfig.as_smoke)",
    )
    args = parser.parse_args()

    run = load_run_config(args.config, args.options, smoke=args.smoke)
    pl.seed_everything(run.data.seed, workers=True)

    organ_set = load_organ_set(run.model.organ_map)
    print(
        f"[ORGAN-MAP] {organ_set.name}: {organ_set.num_organs} organs",
        flush=True,
    )
    print_run_summary(run)

    output_dir = run.output_dir or (OUTPUTS / "runs" / "adhoc")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_dataloaders(run, organ_set)
    model = build_vlm(run.model, run.training)
    trainable, frozen = trainable_report(model.siglip)
    num_train = len(train_loader.dataset)
    num_val = len(val_loader.dataset)
    print(f"[DATA] train={num_train} val={num_val}", flush=True)

    (output_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "config_path": str(Path(args.config).resolve()),
                "overrides": args.options,
                "resume_from": run.training.resume_from,
                "organ_map": organ_set.name,
                "training": asdict(run.training),
                "data": asdict(run.data),
                "model": {
                    "architecture": run.model.architecture,
                    "img_size": list(run.model.img_size),
                    "crop_size": list(run.model.crop_size),
                    "patch_size": list(run.model.patch_size),
                    "image_grid_size": list(run.model.image_grid_size),
                    "pretrained_weights": run.model.pretrained_weights,
                    "layer_scale": [
                        run.model.backbone_layer_scale_init_value,
                        run.model.combiner_layer_scale_init_value,
                    ],
                    "drop_prob": run.model.drop_prob,
                    "text_tokenizer": run.model.text_tokenizer,
                    "trainable_params": trainable,
                    "frozen_params": frozen,
                },
                "num_train": num_train,
                "num_val": num_val,
                "cuda": torch.cuda.is_available(),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(
        f"[MODEL] {run.model.architecture}: text {run.model.text_tokenizer}, "
        f"trainable {trainable / 1e6:.1f}M, frozen {frozen / 1e6:.1f}M",
        flush=True,
    )

    trainer = build_trainer(run, output_dir)
    try:
        trainer.fit(
            model,
            train_loader,
            val_loader,
            ckpt_path=run.training.resume_from or None,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise


if __name__ == "__main__":
    main()
