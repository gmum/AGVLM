"""CLI entrypoint."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from eval.harness.amp import AMP_CHOICES, parse_amp
from eval.harness.checkpoint import CHECKPOINT_DIR_ENV, normalize_ckpt_tag
from eval.contracts.task import RunConfig
from eval.harness.registry import (
    DATASETS,
    MODELS,
    TASKS,
    get_dataset,
    get_model,
    get_task,
)
from eval.harness.report import (
    REPORT_BEGIN,
    REPORT_END,
    emit,
    emit_rows,
    print_human_report,
)
from eval.harness.seed import seed_everything

logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an encoder VLM (stdout human, stderr key=value)."
    )
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--dataset", default="merlin", choices=sorted(DATASETS))
    parser.add_argument("--split", default="val")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--amp",
        default=parse_amp(os.environ.get("AMP")),
        choices=AMP_CHOICES,
        help="Frozen-forward precision: none (float32), bf16, or fp16.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-positives", type=int, default=20)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument(
        "--seg-epochs", type=int, default=int(os.environ.get("SEG_EPOCHS", 10))
    )
    parser.add_argument(
        "--seg-lr", type=float, default=float(os.environ.get("SEG_LR", 1e-3))
    )
    parser.add_argument(
        "--seg-batch",
        type=int,
        default=int(os.environ.get("SEG_BATCH", 16384)),
        help="Tokens per linear-probe step.",
    )
    parser.add_argument(
        "--seg-steps",
        type=int,
        default=int(os.environ.get("SEG_STEPS", 0)),
        help="Max studies per epoch (0 = the whole train split).",
    )
    parser.add_argument(
        "--seg-weight-decay",
        type=float,
        default=float(os.environ.get("SEG_WEIGHT_DECAY", 1e-4)),
    )
    parser.add_argument(
        "--seg-patience",
        type=int,
        default=int(os.environ.get("SEG_PATIENCE", 5)),
    )
    parser.add_argument(
        "--seg-val-limit",
        type=int,
        default=int(os.environ.get("SEG_VAL_LIMIT", 32)),
        help="Validation studies used for per-epoch selection (0 = all).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Absolute path to a .ckpt (overrides CKPT= / run resolution).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path(os.environ[CHECKPOINT_DIR_ENV])
        if os.environ.get(CHECKPOINT_DIR_ENV)
        else None,
        help="Directory to resolve CKPT= in (also $CHECKPOINT_DIR).",
    )
    parser.add_argument(
        "--ckpt",
        default=os.environ.get("CKPT", "last"),
        help="Checkpoint selector: last | best | filename (default: $CKPT or last).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        default=os.environ.get("EVAL_CACHE", "1") in ("0", "false", "FALSE"),
        help="Skip the embed disk cache (also EVAL_CACHE=0).",
    )
    parser.add_argument(
        "--no-dense-cache",
        action="store_true",
        default=os.environ.get("EVAL_DENSE_CACHE", "1") in ("0", "false", "FALSE"),
        help="Skip the dense-token cache used by segmentation (EVAL_DENSE_CACHE=0).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        default=os.environ.get("SMOKE", "") in ("1", "true", "TRUE"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    args = _parse_args(argv)
    seed_everything(args.seed)

    limit = args.limit
    if args.smoke and limit <= 0:
        limit = 32

    ckpt_tag = normalize_ckpt_tag(args.ckpt)
    cfg = RunConfig(
        seed=args.seed,
        device=args.device,
        amp=args.amp,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        limit=limit,
        folds=args.folds,
        min_positives=args.min_positives,
        bootstrap=args.bootstrap,
        seg_epochs=args.seg_epochs,
        seg_lr=args.seg_lr,
        seg_batch=args.seg_batch,
        seg_steps=args.seg_steps,
        seg_weight_decay=args.seg_weight_decay,
        seg_patience=args.seg_patience,
        seg_val_limit=args.seg_val_limit,
        smoke=args.smoke,
        ckpt=ckpt_tag,
        split=args.split,
        extra={
            "no_cache": bool(args.no_cache),
            "no_dense_cache": bool(args.no_dense_cache),
        },
    )

    model_kwargs: dict = {"device": args.device, "ckpt": args.ckpt}
    if args.checkpoint is not None:
        model_kwargs["checkpoint"] = args.checkpoint
    if args.checkpoint_dir is not None:
        model_kwargs["checkpoint_dir"] = args.checkpoint_dir

    print(REPORT_BEGIN, file=sys.stderr, flush=True)
    emit("config.model", args.model)
    emit("config.task", args.task)
    emit("config.dataset", args.dataset)
    emit("config.split", args.split)
    emit("config.ckpt", ckpt_tag)
    emit("config.seed", args.seed)
    emit("config.device", args.device)
    emit("config.amp", args.amp)
    emit("config.checkpoint_dir", args.checkpoint_dir or "")
    emit("config.limit", limit)
    emit("config.folds", args.folds)
    emit("config.seg_epochs", args.seg_epochs)
    emit("config.seg_steps", args.seg_steps)
    emit("config.seg_lr", args.seg_lr)
    emit("config.seg_batch", args.seg_batch)
    emit("config.seg_val_limit", args.seg_val_limit)
    emit("config.smoke", int(args.smoke))
    emit("config.job_id", os.environ.get("JOB_ID", "local"))

    try:
        model = get_model(args.model, **model_kwargs)
        ckpt_tag = getattr(model, "ckpt_tag", ckpt_tag)
        cfg.ckpt = ckpt_tag
        emit("config.ckpt", ckpt_tag)
        emit("config.checkpoint", model.checkpoint or "")
        dataset = get_dataset(
            args.dataset,
            split=args.split,
            limit=limit,
            seed=args.seed,
        )
        emit("config.n_studies", len(dataset))
        task = get_task(args.task)
        result = task.run(model, dataset, cfg)
    except Exception as exc:  # noqa: BLE001
        emit("error", repr(exc))
        print(REPORT_END, file=sys.stderr, flush=True)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    emit("result.skipped", int(result.skipped))
    if result.skipped:
        emit("result.reason", result.reason or "")
        print(REPORT_END, file=sys.stderr, flush=True)
        print_human_report(
            model=args.model,
            task=args.task,
            checkpoint=str(model.checkpoint) if model.checkpoint else None,
            n_studies=len(dataset),
            seed=args.seed,
            summary={},
            rows=[],
            skipped=True,
            reason=result.reason,
        )
        return 0

    for key, value in result.summary.items():
        if isinstance(value, float):
            emit(f"summary.{key}", f"{value:.6g}")
        else:
            emit(f"summary.{key}", value)
    emit_rows(result.rows)
    print(REPORT_END, file=sys.stderr, flush=True)

    print_human_report(
        model=args.model,
        task=args.task,
        checkpoint=str(model.checkpoint) if model.checkpoint else None,
        n_studies=len(dataset),
        seed=args.seed,
        summary=result.summary,
        rows=result.rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
