"""Geometry for dense token features."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "TokenGeometry",
    "dense_grid_labels",
    "pad_to_shape",
    "pooled_majority",
    "regular_centers",
    "regular_geometry",
    "regular_token_features",
    "scatter_token_features",
    "scatter_token_features_grad",
    "token_labels_from_seg",
    "token_predictions_to_volume",
]

Size3 = tuple[int, int, int]


@dataclass(frozen=True)
class TokenGeometry:
    """One study's token boxes, flattened and detached."""

    centers: np.ndarray
    extents: np.ndarray
    valid: np.ndarray
    volume_shape: Size3


def _raster_order(grid: Size3, order: str) -> torch.Tensor:
    """Flat token index -> ``(d, h, w)`` grid coordinate."""
    d, h, w = (int(v) for v in grid)
    axes = torch.stack(
        torch.meshgrid(
            torch.arange(d),
            torch.arange(h),
            torch.arange(w),
            indexing="ij",
        ),
        dim=-1,
    )
    if order == "channel_major":
        flat = axes.reshape(-1, 3)
    elif order == "idiomatic":
        flat = axes.permute(2, 1, 0, 3).reshape(-1, 3)
    else:
        raise ValueError(f"unknown raster order: {order!r}")
    return flat


def regular_centers(
    grid: Size3,
    patch_size: Size3,
    *,
    order: str = "channel_major",
) -> torch.Tensor:
    """``(L, 3)`` voxel centers for a regular token grid."""
    coords = _raster_order(grid, order).float()
    patch = torch.tensor(patch_size, dtype=torch.float32)
    return (coords + 0.5) * patch


def regular_geometry(
    grid: Size3,
    patch_size: Size3,
    *,
    order: str = "channel_major",
    volume_shape: Size3 | None = None,
) -> TokenGeometry:
    """Token boxes for a regular grid, in the preprocessed volume's axes."""
    centers = regular_centers(grid, patch_size, order=order).numpy()
    length = centers.shape[0]
    extents = np.tile(np.asarray(patch_size, dtype=np.int32), (length, 1))
    shape = volume_shape or tuple(
        int(g * p) for g, p in zip(grid, patch_size, strict=True)
    )
    return TokenGeometry(
        centers=centers.astype(np.float32),
        extents=extents,
        valid=np.ones(length, dtype=bool),
        volume_shape=(int(shape[0]), int(shape[1]), int(shape[2])),
    )


def regular_token_features(
    tokens: torch.Tensor,
    grid: Size3,
    patch_size: Size3,
    *,
    order: str = "channel_major",
    volume_shape: Size3 | None = None,
):
    """A :class:`TokenFeatures` bundle for a regular ViT grid."""
    from eval.contracts.model import TokenFeatures

    geometry = regular_geometry(
        grid, patch_size, order=order, volume_shape=volume_shape
    )
    return TokenFeatures(
        tokens=tokens,
        grid=grid,
        valid=torch.ones(
            (tokens.shape[0], tokens.shape[1]),
            dtype=torch.bool,
            device=tokens.device,
        ),
        centers=torch.as_tensor(
            geometry.centers, device=tokens.device
        ).unsqueeze(0),
        extents=torch.as_tensor(
            geometry.extents, device=tokens.device
        ).unsqueeze(0),
        volume_shape=geometry.volume_shape,
        patch_size=patch_size,
    )


def pad_to_shape(seg: torch.Tensor, shape: Sequence[int], value: int = 0) -> torch.Tensor:
    """Pad a ``(D, H, W)`` or ``(B, D, H, W)`` label volume on the far faces."""
    if seg.ndim not in (3, 4):
        raise ValueError(f"expected (D,H,W) or (B,D,H,W), got {tuple(seg.shape)}")
    spatial = seg.shape[-3:]
    pad = []
    for current, target in zip(reversed(spatial), reversed(shape), strict=True):
        pad.extend([0, max(int(target) - int(current), 0)])
    return F.pad(seg, pad, value=value) if any(pad) else seg


def _iter_extent_groups(
    extents: np.ndarray,
) -> list[tuple[tuple[int, int, int], np.ndarray]]:
    """Token indices grouped by their integer ``(d, h, w)`` token extent."""
    groups: dict[tuple[int, int, int], list[int]] = {}
    for index, extent in enumerate(extents):
        key = (int(extent[0]), int(extent[1]), int(extent[2]))
        groups.setdefault(key, []).append(index)
    return [
        (key, np.asarray(indices, dtype=np.int64))
        for key, indices in sorted(groups.items())
    ]


def pooled_majority(
    seg: torch.Tensor,
    extent: Sequence[int],
    *,
    num_classes: int,
) -> torch.Tensor:
    """Majority label in every ``extent``-sized block, without a one-hot volume."""
    if seg.ndim == 4:
        if seg.shape[0] != 1:
            raise ValueError("pooled_majority takes one volume at a time")
        seg = seg[0]
    shape = tuple(int(v) for v in seg.shape)
    edge = (int(extent[0]), int(extent[1]), int(extent[2]))
    padded = tuple(-(-dim // e) * e for dim, e in zip(shape, edge, strict=True))
    seg = pad_to_shape(seg.detach().cpu().long(), padded, value=0).clamp(
        min=0, max=num_classes - 1
    )
    gd, gh, gw = (padded[axis] // edge[axis] for axis in range(3))
    blocks = seg.reshape(gd, edge[0], gh, edge[1], gw, edge[2])
    blocks = blocks.permute(0, 2, 4, 1, 3, 5).reshape(gd * gh * gw, -1)
    n_blocks, block_volume = blocks.shape
    flat = blocks.reshape(-1)
    offsets = (
        torch.arange(n_blocks, dtype=torch.long) * num_classes
    ).repeat_interleave(block_volume)
    counts = torch.bincount(
        flat + offsets, minlength=n_blocks * num_classes
    ).reshape(n_blocks, num_classes)
    return counts.argmax(dim=1).reshape(gd, gh, gw)


def token_labels_from_seg(
    seg: torch.Tensor,
    centers: torch.Tensor | np.ndarray,
    extents: torch.Tensor | np.ndarray,
    *,
    num_classes: int,
    valid: torch.Tensor | np.ndarray | None = None,
) -> torch.Tensor:
    """Majority class inside every token's voxel box."""
    if seg.ndim == 4:
        if seg.shape[0] != 1:
            raise ValueError("token_labels_from_seg takes one volume at a time")
        seg = seg[0]
    centers = (
        centers.detach().cpu().numpy() if torch.is_tensor(centers) else np.asarray(centers)
    )
    extents = (
        extents.detach().cpu().numpy() if torch.is_tensor(extents) else np.asarray(extents)
    )
    labels = torch.zeros(len(centers), dtype=torch.long)

    for extent, indices in _iter_extent_groups(extents):
        if any(v <= 0 for v in extent):
            raise ValueError(f"token extent must be positive, got {extent}")
        pooled = pooled_majority(seg, extent, num_classes=num_classes)
        pooled_shape = tuple(int(v) for v in pooled.shape)
        starts = np.floor(
            (centers[indices] - np.asarray(extent, dtype=np.float32) / 2.0)
        ).astype(np.int64)
        starts[:, 0] = np.clip(starts[:, 0] // extent[0], 0, pooled_shape[0] - 1)
        starts[:, 1] = np.clip(starts[:, 1] // extent[1], 0, pooled_shape[1] - 1)
        starts[:, 2] = np.clip(starts[:, 2] // extent[2], 0, pooled_shape[2] - 1)
        labels[torch.from_numpy(indices)] = pooled[
            torch.from_numpy(starts[:, 0]),
            torch.from_numpy(starts[:, 1]),
            torch.from_numpy(starts[:, 2]),
        ]
    if valid is not None:
        valid_np = (
            valid.detach().cpu().numpy() if torch.is_tensor(valid) else np.asarray(valid)
        )
        labels[~torch.from_numpy(valid_np.astype(bool))] = 0
    return labels


def token_predictions_to_volume(
    predictions: torch.Tensor | np.ndarray,
    centers: torch.Tensor | np.ndarray,
    extents: torch.Tensor | np.ndarray,
    *,
    volume_shape: Sequence[int],
    valid: torch.Tensor | np.ndarray | None = None,
) -> torch.Tensor:
    """Scatter per-token class ids back to a dense ``(D, H, W)`` volume."""
    pred = (
        predictions.detach().cpu()
        if torch.is_tensor(predictions)
        else torch.as_tensor(predictions)
    ).long()
    centers = (
        centers.detach().cpu().numpy() if torch.is_tensor(centers) else np.asarray(centers)
    )
    extents = (
        extents.detach().cpu().numpy() if torch.is_tensor(extents) else np.asarray(extents)
    )
    if valid is not None:
        valid_np = (
            valid.detach().cpu().numpy() if torch.is_tensor(valid) else np.asarray(valid)
        )
    else:
        valid_np = np.ones(len(centers), dtype=bool)

    shape = tuple(int(v) for v in volume_shape)
    out = torch.zeros(shape, dtype=torch.long)

    for extent, indices in _iter_extent_groups(extents):
        if any(v <= 0 for v in extent):
            raise ValueError(f"token extent must be positive, got {extent}")
        lattice = tuple(
            -(-shape[axis] // extent[axis]) for axis in range(3)
        )
        block = torch.full(lattice, -1, dtype=torch.long)
        mask = torch.zeros(lattice, dtype=torch.bool)
        starts = np.floor(
            (centers[indices] - np.asarray(extent, dtype=np.float32) / 2.0)
        ).astype(np.int64)
        for row, index in zip(starts, indices, strict=True):
            cell = tuple(
                int(np.clip(row[axis] // extent[axis], 0, lattice[axis] - 1))
                for axis in range(3)
            )
            block[cell] = int(pred[index]) if valid_np[index] else 0
            mask[cell] = True
        block_volume = F.interpolate(
            block[None, None].float(), size=shape, mode="nearest"
        )[0, 0].long()
        mask_volume = F.interpolate(
            mask[None, None].float(), size=shape, mode="nearest"
        )[0, 0].bool()
        out = torch.where(mask_volume, block_volume, out)
    return out


def dense_grid_labels(
    seg: torch.Tensor,
    edge: int,
    *,
    num_classes: int,
) -> torch.Tensor:
    """Majority label on a regular ``edge``-voxel grid, for the conv probe."""
    if seg.ndim == 4:
        if seg.shape[0] != 1:
            raise ValueError("dense_grid_labels takes one volume at a time")
        seg = seg[0]
    return pooled_majority(
        seg, (edge, edge, edge), num_classes=num_classes
    ).to(torch.int16)


def scatter_token_features(
    tokens: torch.Tensor,
    centers: torch.Tensor | np.ndarray,
    extents: torch.Tensor | np.ndarray,
    *,
    volume_shape: Sequence[int],
    edge: int,
    valid: torch.Tensor | np.ndarray | None = None,
) -> torch.Tensor:
    """Scatter variable-size token features onto a regular ``edge`` grid."""
    if tokens.ndim != 2:
        raise ValueError(f"expected tokens (L, C), got {tuple(tokens.shape)}")
    shape = tuple(int(v) for v in volume_shape)
    grid = tuple(-(-dim // edge) for dim in shape)
    channels = int(tokens.shape[1])
    total = torch.zeros((channels, *grid), dtype=torch.float32)
    count = torch.zeros(grid, dtype=torch.float32)

    centers_np = (
        centers.detach().cpu().numpy() if torch.is_tensor(centers) else np.asarray(centers)
    )
    extents_np = (
        extents.detach().cpu().numpy() if torch.is_tensor(extents) else np.asarray(extents)
    )
    if valid is None:
        valid_np = np.ones(len(centers_np), dtype=bool)
    else:
        valid_np = (
            valid.detach().cpu().numpy() if torch.is_tensor(valid) else np.asarray(valid)
        )
    tokens_cpu = tokens.detach().float().cpu()

    for index in range(len(centers_np)):
        if not valid_np[index]:
            continue
        extent = np.asarray(extents_np[index], dtype=np.float32)
        half = extent / 2.0
        low = np.floor((centers_np[index] - half) / edge).astype(int)
        high = np.floor((centers_np[index] + half - 1e-3) / edge).astype(int)
        low = np.clip(low, 0, np.asarray(grid) - 1)
        high = np.clip(high, 0, np.asarray(grid) - 1)
        feature = tokens_cpu[index]
        for d in range(low[0], high[0] + 1):
            for h in range(low[1], high[1] + 1):
                for w in range(low[2], high[2] + 1):
                    total[:, d, h, w] += feature
                    count[d, h, w] += 1.0

    return total / count.clamp(min=1.0).unsqueeze(0)


def scatter_token_features_grad(
    tokens: torch.Tensor,
    centers: torch.Tensor,
    extents: torch.Tensor,
    *,
    volume_shape: Sequence[int],
    edge: int,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Like :func:`scatter_token_features`, but keeps ``tokens`` on-device with grad."""
    if tokens.ndim != 2:
        raise ValueError(f"expected tokens (L, C), got {tuple(tokens.shape)}")
    shape = tuple(int(v) for v in volume_shape)
    grid = tuple(-(-dim // edge) for dim in shape)
    channels = int(tokens.shape[1])
    device = tokens.device
    dtype = tokens.dtype
    total = torch.zeros((channels, *grid), device=device, dtype=dtype)
    count = torch.zeros(grid, device=device, dtype=dtype)

    centers_np = centers.detach().float().cpu().numpy()
    extents_np = extents.detach().float().cpu().numpy()
    if valid is None:
        valid_np = np.ones(len(centers_np), dtype=bool)
    else:
        valid_np = valid.detach().cpu().numpy().astype(bool)

    for index in range(len(centers_np)):
        if not valid_np[index]:
            continue
        extent = np.asarray(extents_np[index], dtype=np.float32)
        half = extent / 2.0
        low = np.floor((centers_np[index] - half) / edge).astype(int)
        high = np.floor((centers_np[index] + half - 1e-3) / edge).astype(int)
        low = np.clip(low, 0, np.asarray(grid) - 1)
        high = np.clip(high, 0, np.asarray(grid) - 1)
        feature = tokens[index]
        for d in range(int(low[0]), int(high[0]) + 1):
            for h in range(int(low[1]), int(high[1]) + 1):
                for w in range(int(low[2]), int(high[2]) + 1):
                    total[:, d, h, w] = total[:, d, h, w] + feature
                    count[d, h, w] = count[d, h, w] + 1

    return total / count.clamp(min=1.0).unsqueeze(0)
