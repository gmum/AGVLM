"""Ground-truth masks to the two questions the objective asks about them."""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["intact_organ_mask", "token_flags"]

Size3 = tuple[int, int, int]


def intact_organ_mask(segs: torch.Tensor, num_organs: int) -> torch.Tensor:
    """``(B, O)`` bool: organ present in the crop *and* clear of its faces."""
    device = segs.device
    organ_ids = torch.arange(1, num_organs + 1, device=device)

    faces = torch.zeros(segs.shape, dtype=torch.bool, device=device)
    faces[:, 0] = faces[:, -1] = True
    faces[:, :, 0] = faces[:, :, -1] = True
    faces[:, :, :, 0] = faces[:, :, :, -1] = True

    present = torch.zeros(segs.shape[0], num_organs, dtype=torch.bool, device=device)
    touching = torch.zeros_like(present)
    for organ in range(num_organs):
        mask = segs == organ_ids[organ]
        present[:, organ] = mask.any(dim=(1, 2, 3))
        touching[:, organ] = (mask & faces).any(dim=(1, 2, 3))
    return present & ~touching


def token_flags(
    segs: torch.Tensor,
    patch_size: Size3,
    num_organs: int,
) -> torch.Tensor:
    """``(B, O, L)`` bool: does organ ``o`` occupy any voxel of token ``k``?"""
    device = segs.device
    kernel = tuple(int(p) for p in patch_size)
    organ_ids = torch.arange(1, num_organs + 1, device=device)
    num_tokens = 1
    for extent, patch in zip(segs.shape[1:], kernel, strict=True):
        num_tokens *= extent // patch

    flags = torch.zeros(
        segs.shape[0], num_organs, num_tokens, dtype=torch.bool, device=device
    )
    for organ in range(num_organs):
        mask = (segs == organ_ids[organ]).unsqueeze(1).float()
        pooled = F.max_pool3d(mask, kernel_size=kernel, stride=kernel)
        flags[:, organ] = pooled.flatten(1) > 0
    return flags
