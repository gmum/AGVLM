"""The bidirectional Mamba block."""

from __future__ import annotations

from functools import partial
from typing import Any, Protocol

import torch
import torch.nn as nn

__all__ = [
    "MIXERS",
    "BidirectionalMambaBlock",
    "MixerFactory",
    "mamba2_mixer_factory",
    "resolve_mixer",
]


MIXERS = ("mamba2",)


class MixerFactory(Protocol):
    """Builds one selective-scan mixer from SSM hyperparameters."""

    def __call__(
        self,
        *,
        d_model: int,
        d_state: int,
        d_conv: int,
        expand: int,
        **kwargs: Any,
    ) -> nn.Module: ...


def mamba2_mixer_factory(**kwargs: Any) -> nn.Module:
    """``mamba_ssm.Mamba2``, imported lazily."""
    from mamba_ssm import Mamba2

    return Mamba2(**kwargs)


def resolve_mixer(name: str, *, headdim: int | None = None) -> MixerFactory:
    """``model.mixer`` -> the factory that builds it."""
    if name == "mamba2":
        if headdim is None:
            return mamba2_mixer_factory
        return partial(mamba2_mixer_factory, headdim=headdim)
    raise ValueError(f"unknown mixer {name!r}; expected one of {list(MIXERS)}")


def _reverse_seq_idx(seq_idx: torch.Tensor) -> torch.Tensor:
    """The sequence index of the reversed sequence, renumbered increasing."""
    flipped = torch.flip(seq_idx, dims=[1])
    starts = torch.ones_like(flipped, dtype=torch.bool)
    starts[:, 1:] = flipped[:, 1:] != flipped[:, :-1]
    return (starts.cumsum(dim=1) - 1).to(torch.int32)


class BidirectionalMambaBlock(nn.Module):
    """Pre-norm residual block over ``(B, L, D)`` tokens."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        mixer_factory: MixerFactory = mamba2_mixer_factory,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.norm = nn.LayerNorm(d_model)
        mixer_kwargs = {
            "d_model": d_model,
            "d_state": d_state,
            "d_conv": d_conv,
            "expand": expand,
        }
        self.mamba_fwd = mixer_factory(**mixer_kwargs)
        self.mamba_bwd = mixer_factory(**mixer_kwargs)

    def modulate(
        self, x: torch.Tensor, token_organ: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The normalised input, unchanged."""
        return x

    def combine(
        self, update: torch.Tensor, token_field: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The averaged scan update, unchanged."""
        return update

    def forward(
        self,
        x: torch.Tensor,
        token_organ: torch.Tensor | None = None,
        token_field: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``(B, L, D) -> (B, L, D)``, same shape."""
        residual = x
        x = self.modulate(self.norm(x), token_organ)
        flipped = torch.flip(x, dims=[1])
        if seq_idx is None:
            forward = self.mamba_fwd(x)
            backward = torch.flip(self.mamba_bwd(flipped), dims=[1])
        else:
            forward = self.mamba_fwd(x, seq_idx=seq_idx)
            backward = torch.flip(
                self.mamba_bwd(flipped, seq_idx=_reverse_seq_idx(seq_idx)), dims=[1]
            )
        update = 0.5 * (forward + backward)
        return residual + self.combine(update, token_field)
