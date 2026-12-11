"""Training entry point for ag-vlm-v3."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy

from anatomy_guided.callbacks import ExtendCosineSchedule, SaveLast
from anatomy_guided.runtime.memory import report as memory_report

from .config import RunConfigV3, load_run_config, print_run_summary
from .config.paths import OUTPUTS, PLOT_DIR
from .data import build_dataloaders
from .models import build_module

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SUMMARY_METRICS = (
    "train_seg_loss",
    "train_siglip_loss",
    "train_organ_loss",
    "train_logit_scale",
    "train_token_affinity_loss",
    "train_pos_prob_mean",
    "train_neg_prob_mean",
    "val_organ_loss",
    "val_logit_scale",
    "val_seg_loss",
    "val_siglip_loss",
    "val_seg_dice",
    "val_seg_dice_soft",
    "val_token_affinity_loss",
    "val_pos_prob_mean",
    "val_neg_prob_mean",
)


class EpochSummary(Callback):
    """One human line and one JSON line per epoch, rank 0 only."""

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

        record: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": float(train),
            "val_loss": float(val),
            "lr": float(lr),
        }
        extra = ""
        for key in SUMMARY_METRICS:
            value = metrics.get(key)
            if value is None:
                continue
            name = key.removesuffix("_loss").replace("_", "-")
            extra += f" | {name}={float(value):.4f}"
            record[key] = float(value)

        print(
            f"\n[LOG] Epoch {epoch:03d} | train_loss={float(train):.4f} "
            f"| val_loss={float(val):.4f} | lr={lr:.2e}{extra}\n",
            flush=True,
        )
        print(
            "[METRIC] " + json.dumps(record, sort_keys=True),
            file=sys.stderr,
            flush=True,
        )


def build_trainer(run: RunConfigV3, output_dir: Path) -> pl.Trainer:
    training = run.training
    gpus = int(training.gpus)

    callbacks: list[Callback] = [
        ModelCheckpoint(
            dirpath=output_dir / "checkpoints",
            filename="ag-vlm-v3-{epoch:02d}-{val_loss:.4f}",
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
        strategy=DDPStrategy(find_unused_parameters=False) if gpus > 1 else "auto",
        callbacks=callbacks,
        limit_train_batches=training.limit_train_batches,
        limit_val_batches=training.limit_val_batches,
        log_every_n_steps=training.log_every_n_steps,
        default_root_dir=str(output_dir),
        precision=training.precision,
        accumulate_grad_batches=training.accumulate_grad_batches,
        gradient_clip_val=training.clip_grad_norm or None,
        enable_model_summary=False,
        **extra,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ag_vlm_v3.train",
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
        help="one epoch over a handful of batches (see TrainConfigV3.as_smoke)",
    )
    args = parser.parse_args()

    run = load_run_config(args.config, args.options, smoke=args.smoke)
    pl.seed_everything(run.training.seed, workers=True)

    from shared.data import load_organ_set

    organ_set = load_organ_set(run.model.organ_map)
    organ_names = list(organ_set.names)
    print(
        f"[ORGAN-MAP] {organ_set.name}: {organ_set.num_organs} organs: "
        + ", ".join(f"{i + 1}={n}" for i, n in enumerate(organ_names)),
        flush=True,
    )
    print_run_summary(run)

    output_dir = run.output_dir or _default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    print(memory_report("startup"), flush=True)

    train_loader, val_loader = build_dataloaders(run, organ_set)
    model = build_module(run, organ_names)
    print(memory_report("after model construction"), flush=True)

    (output_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "config": "anatomy-guided-v3",
                "config_path": str(Path(args.config).resolve()),
                "overrides": args.options,
                "organ_map": organ_set.name,
                "organ_names": organ_names,
                "seed": run.training.seed,
                "num_train": len(train_loader.dataset),
                "num_val": len(val_loader.dataset),
                "cuda": torch.cuda.is_available(),
                "extras": {
                    "predicted_after_epoch": run.extras.predicted_after_epoch,
                    "text_tower_trainable_layers": (
                        run.extras.text_tower_trainable_layers
                    ),
                    "text_tower_train_layer_norms": (
                        run.extras.text_tower_train_layer_norms
                    ),
                },
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    trainer = build_trainer(run, output_dir)
    print(memory_report("before fit"), flush=True)

    detect_anomaly = os.environ.get("TORCH_DETECT_ANOMALY", "0") == "1"
    if detect_anomaly:
        print(
            "[CFG] autograd anomaly detection on: backward is 2-5x slower and "
            "names the op that first returns nan",
            flush=True,
        )
    try:
        with torch.autograd.set_detect_anomaly(detect_anomaly):
            trainer.fit(
                model,
                train_loader,
                val_loader,
                ckpt_path=run.training.resume_from or None,
            )
    except torch.cuda.OutOfMemoryError:
        print(memory_report("CUDA-OOM caught around trainer.fit"), flush=True)
        torch.cuda.empty_cache()
        raise
    print(memory_report("fit finished"), flush=True)


def _default_output_dir() -> Path:
    return OUTPUTS / "runs" / "adhoc"


if __name__ == "__main__":
    main()
