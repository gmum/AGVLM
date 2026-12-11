"""Fail-fast finite guards and an optional magnitude trace."""

from __future__ import annotations

import os
import sys

import torch

__all__ = [
    "check_finite",
    "report_norms",
    "report_stats",
    "stats_enabled",
    "watch",
]


def stats_enabled() -> bool:
    """Whether the magnitude trace was switched on for this process."""
    return os.environ.get("AG_VLM_STATS", "0") == "1"


def check_finite(stage: str, *tensors: torch.Tensor) -> None:
    """Raise naming the first tensor of ``stage`` that carries nan or inf."""
    for tensor in tensors:
        if bool(torch.isfinite(tensor).all()):
            continue
        frac = (~torch.isfinite(tensor)).to(torch.float32).mean().item()
        print(f"NAN\tstage={stage}\tfrac={frac:.6f}", file=sys.stderr, flush=True)
        raise RuntimeError(
            f"[NAN] {stage} carries {frac:.5%} non-finite elements, "
            f"shape {tuple(tensor.shape)}"
        )


def watch(stage: str, tensor: torch.Tensor) -> None:
    """Print the gradient arriving at ``stage`` during backward."""
    if not stats_enabled() or not tensor.requires_grad:
        return

    def _report(grad: torch.Tensor) -> None:
        nan = int(torch.isnan(grad).sum())
        inf = int(torch.isinf(grad).sum())
        absmax = float(grad.detach().abs().max())
        print(
            f"GRAD\tstage={stage}\tnan={nan}\tinf={inf}\tabsmax={absmax:.4f}",
            file=sys.stderr,
            flush=True,
        )

    tensor.register_hook(_report)


def report_norms(stage: str, tensor: torch.Tensor) -> None:
    """Print the row-norm range of a projection that feeds an L2 normalise."""
    if not stats_enabled():
        return
    norms = tensor.detach().float().norm(dim=-1)
    print(
        f"NORMS\tstage={stage}\tmin={float(norms.min()):.6f}"
        f"\tmax={float(norms.max()):.4f}\tmean={float(norms.mean()):.4f}",
        file=sys.stderr,
        flush=True,
    )


def report_stats(stage: str, tensor: torch.Tensor) -> None:
    """Print ``absmax``/``std`` and a row-extreme count for one stage."""
    if not stats_enabled():
        return
    values = tensor.detach().float()
    absmax = values.abs()
    std = float(values.std()) if values.numel() > 1 else 0.0
    if values.dim() > 1:
        rows = absmax.flatten(start_dim=1).amax(dim=1)
        rows_absmax = float(rows.max())
        rows_over_100 = int((rows > 100.0).sum())
        row_std_min = float(values.flatten(start_dim=1).std(dim=1).min())
    else:
        rows_absmax = float(absmax.max())
        rows_over_100 = int((absmax > 100.0).sum())
        row_std_min = std
    print(
        f"STATS\tstage={stage}\tabsmax={float(absmax.max()):.4f}"
        f"\tstd={std:.4f}\trow_std_min={row_std_min:.6f}"
        f"\trows={tuple(tensor.shape[:-1])}"
        f"\trows_absmax={rows_absmax:.4f}\trows_over_100={rows_over_100}",
        file=sys.stderr,
        flush=True,
    )
