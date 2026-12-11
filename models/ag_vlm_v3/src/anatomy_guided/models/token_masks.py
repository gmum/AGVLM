"""Mask arithmetic on the adaptive partition."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..encoder.patch_embed import ADAPTIVE_EDGES, as_size3, check_layout

__all__ = [
    "downsample_labels_to_layout",
    "gather_token_order",
    "pool_lattice_to_layout",
]


def _flatten_cells(x: torch.Tensor) -> torch.Tensor:
    """``(B, C, gd, gh, gw) -> (B, C, gd*gh*gw)`` in ``flatten_tokens`` order."""
    return x.permute(0, 1, 4, 3, 2).reshape(x.shape[0], x.shape[1], -1)


def gather_token_order(
    x: torch.Tensor, order: torch.Tensor, dim: int = 1
) -> torch.Tensor:
    """Gather a token-indexed tensor into scan order along ``dim``."""
    index = order.to(device=x.device, dtype=torch.long)
    if x.dim() == 2:
        return torch.gather(x, 1, index)
    shape = [1] * x.dim()
    shape[0] = index.shape[0]
    shape[dim] = index.shape[1]
    target = [x.shape[axis] for axis in range(x.dim())]
    target[dim] = index.shape[1]
    index = index.reshape(shape).expand(target)
    return torch.gather(x, dim, index)


def pool_lattice_to_layout(
    lattice: torch.Tensor, layout: dict[str, Any], num_organs: int
) -> torch.Tensor:
    """``(B, K, D/4, H/4, W/4) -> (B, K, L)``: mean over each token's block."""
    layout = check_layout(layout)
    fine_edge = ADAPTIVE_EDGES[0]
    length = int(layout["tier"].shape[1])
    out = lattice.new_zeros(lattice.shape[0], num_organs, length)
    tier = layout["tier"]
    slot = layout["slot"]
    valid = layout["valid"]

    for index, edge in enumerate(ADAPTIVE_EDGES):
        factor = edge // fine_edge
        pooled = (
            lattice
            if factor == 1
            else F.avg_pool3d(lattice, kernel_size=factor, stride=factor)
        )
        flat = _flatten_cells(pooled)
        keep = valid & (tier == index)
        batch, row = keep.nonzero(as_tuple=True)
        if batch.numel() == 0:
            continue
        cells = slot[batch, row].to(torch.long)
        out[batch, :, row] = flat[batch, :, cells]
    return out


@torch.no_grad()
def downsample_labels_to_layout(
    labels: torch.Tensor,
    layout: dict[str, Any],
    num_organs: int,
    chunk_size: int = 2,
    batch_chunk: int = 1,
) -> torch.Tensor:
    """``(B, D, H, W)`` dense ids -> ``(B, K, L)`` per-token organ presence."""
    if batch_chunk < 1:
        raise ValueError(f"batch_chunk must be >= 1, got {batch_chunk}")
    layout = check_layout(layout)
    length = int(layout["tier"].shape[1])
    extent = as_size3(tuple(layout["extent"].tolist()))
    if tuple(labels.shape[1:]) != extent:
        labels = labels[:, : extent[0], : extent[1], : extent[2]]
    batch = labels.shape[0]
    device = labels.device
    tier = layout["tier"]
    slot = layout["slot"]
    valid = layout["valid"]
    out = torch.zeros(batch, num_organs, length, device=device)

    for batch_start in range(0, batch, batch_chunk):
        batch_stop = min(batch_start + batch_chunk, batch)
        labels_chunk = labels[batch_start:batch_stop]
        valid_chunk = valid[batch_start:batch_stop]
        tier_chunk = tier[batch_start:batch_stop]
        slot_chunk = slot[batch_start:batch_stop]
        for start in range(0, num_organs, chunk_size):
            width = min(chunk_size, num_organs - start)
            organ_ids = (
                torch.arange(
                    start, start + width, device=device
                ).view(1, width, 1, 1, 1)
                + 1
            )
            onehot = (labels_chunk.unsqueeze(1) == organ_ids).to(torch.float32)
            for index, edge in enumerate(ADAPTIVE_EDGES):
                keep = valid_chunk & (tier_chunk == index)
                batch_rows, token_rows = keep.nonzero(as_tuple=True)
                if batch_rows.numel() == 0:
                    continue
                pooled = F.max_pool3d(onehot, kernel_size=edge, stride=edge)
                flat = _flatten_cells(pooled)
                cells = slot_chunk[batch_rows, token_rows].to(torch.long)
                out[
                    batch_start + batch_rows,
                    start : start + width,
                    token_rows,
                ] = flat[batch_rows, :, cells]
    return out
