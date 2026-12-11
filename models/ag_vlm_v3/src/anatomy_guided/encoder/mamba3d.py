"""``Mamba3DEncoder``: the 3D Vision Mamba vision tower."""

from __future__ import annotations

from typing import Any, TypeVar

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..runtime.finite import check_finite, report_stats, watch
from .block import BidirectionalMambaBlock, MixerFactory, mamba2_mixer_factory
from .patch_embed import (
    PatchEmbedding3D,
    as_size3,
    flatten_tokens,
    inverse,
    token_grid,
)

__all__ = ["DEFAULT_DEPTH", "Mamba3DEncoder"]

Size3 = tuple[int, int, int]

DEFAULT_DEPTH = 24

_Encoder = TypeVar("_Encoder", bound="Mamba3DEncoder")


class Mamba3DEncoder(nn.Module):
    """Bidirectional 3D Mamba encoder with mean pooling (no CLS token)."""

    def __init__(
        self,
        in_channels: int = 1,
        img_size: Size3 = (336, 288, 352),
        patch_size: Size3 = (16, 16, 32),
        embed_dim: int = 192,
        depth: int = DEFAULT_DEPTH,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        proj_dim: int = 256,
        dropout: float = 0.1,
        gradient_checkpointing: bool = False,
        feature_taps: tuple[int, ...] | list[int] | None = None,
        mixer_factory: MixerFactory = mamba2_mixer_factory,
        order: str = "idiomatic",
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.img_size = as_size3(img_size)
        self.patch_size = as_size3(patch_size)
        self.order = order
        self.embed_dim = embed_dim
        self.proj_dim = proj_dim
        self.depth = depth
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.gradient_checkpointing_enabled = gradient_checkpointing
        self.mixer_factory = mixer_factory

        self.feature_taps = self._validate_taps(feature_taps, depth)

        self.patch_embed = self.build_patch_embed()
        self.grid_size = token_grid(self.img_size, self.patch_size)
        self.num_tokens = self.grid_size[0] * self.grid_size[1] * self.grid_size[2]

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(self.build_block(index) for index in range(depth))
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = (
            nn.Linear(embed_dim, proj_dim) if proj_dim != embed_dim else nn.Identity()
        )
        self.apply(self._init_weights)

        self._reported_gc = False
        self._reported_gc_train = False
        self._reported_crop = False


    def build_patch_embed(self) -> nn.Module:
        """The volume-to-token front-end."""
        return PatchEmbedding3D(
            in_channels=self.in_channels,
            embed_dim=self.embed_dim,
            patch_size=self.patch_size,
            order=self.order,
        )

    def build_block(self, index: int) -> BidirectionalMambaBlock:
        """One block of the trunk."""
        return BidirectionalMambaBlock(
            d_model=self.embed_dim,
            d_state=self.d_state,
            d_conv=self.d_conv,
            expand=self.expand,
            mixer_factory=self.mixer_factory,
        )

    @staticmethod
    def _validate_taps(
        feature_taps: tuple[int, ...] | list[int] | None, depth: int
    ) -> tuple[int, ...]:
        if not feature_taps:
            return ()
        taps = tuple(sorted({int(i) for i in feature_taps}))
        for index in taps:
            if not 0 <= index < depth:
                raise ValueError(
                    f"feature_taps index {index} outside encoder depth {depth}"
                )
        return taps

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)


    def add_pos_embed(
        self,
        x: torch.Tensor,
        grid: Size3,
        token_layout: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Add the learned table, interpolating it when ``L`` differs."""
        del token_layout
        length = x.shape[1]
        if length == self.pos_embed.shape[1]:
            return x + self.pos_embed

        pos = inverse(self.pos_embed, self.grid_size, self.order)
        pos = F.interpolate(pos, size=grid, mode="trilinear", align_corners=False)
        return x + flatten_tokens(pos, self.order)


    @staticmethod
    def apply_token_order(x: torch.Tensor, token_order: torch.Tensor) -> torch.Tensor:
        """Gather ``x`` into scan order; ``token_order[k]`` is the raster id."""
        index = token_order.to(device=x.device, dtype=torch.long)
        if x.dim() == 2:
            return torch.gather(x, 1, index)
        return torch.gather(x, 1, index.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


    def organ_inputs(
        self,
        tokens: torch.Tensor,
        token_organ: torch.Tensor | None = None,
        token_order: torch.Tensor | None = None,
        token_field: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Between the order gather and the blocks; returns ``(tokens, labels)``."""
        return tokens, token_organ

    def build_field(
        self, batch: dict[str, Any], patch_size: Size3, num_organs: int
    ) -> torch.Tensor:
        """The per-token field this trunk conditions on."""
        raise NotImplementedError(f"{type(self).__name__} declares no anatomy field")

    def pool(self, normed: torch.Tensor) -> torch.Tensor:
        """The tokens the mean covers; the whole sequence here."""
        return normed

    def aggregate(
        self, tokens: torch.Tensor, valid: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Reduce the tokens :meth:`pool` kept to one vector per study."""
        if valid is None:
            return tokens.mean(dim=1)
        weights = valid.unsqueeze(-1).to(tokens.dtype)
        return (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


    def report_once(
        self,
        tokens: torch.Tensor,
        grid: Size3,
        token_layout: dict[str, Any] | None = None,
    ) -> None:
        """Print the token count and the checkpointing path, once each."""
        cropped = tokens.shape[1] != self.num_tokens
        if cropped and not self._reported_crop:
            self._reported_crop = True
            print(
                f"[CROP] tokens {self.num_tokens} -> {tokens.shape[1]} "
                f"(grid {self.grid_size} -> {grid})",
                flush=True,
            )

        first_eval = not self._reported_gc
        first_train = self.training and not self._reported_gc_train
        if not (first_eval or first_train):
            return
        self._reported_gc = True
        self._reported_gc_train = self._reported_gc_train or self.training
        active = self.gradient_checkpointing_enabled and self.training
        print(
            f"[GC] encoder forward: enabled={self.gradient_checkpointing_enabled} "
            f"training={self.training} -> checkpoint path: {active} "
            f"({tokens.shape[1]} tokens, {len(self.blocks)} blocks)",
            flush=True,
        )


    def _run_blocks(
        self,
        x: torch.Tensor,
        token_organ: torch.Tensor | None,
        token_field: torch.Tensor | None,
        token_seq_idx: torch.Tensor | None,
        want_intermediates: bool,
        tap_set: frozenset[int],
        intermediates: list[torch.Tensor],
    ) -> torch.Tensor:
        checkpointing = self.gradient_checkpointing_enabled and self.training
        extra = () if token_seq_idx is None else (token_seq_idx,)
        for index, block in enumerate(self.blocks):
            x = (
                checkpoint(
                    block, x, token_organ, token_field, *extra, use_reentrant=False
                )  # type: ignore[assignment]
                if checkpointing
                else block(x, token_organ, token_field, *extra)
            )
            watch(f"block {index:02d} out", x)
            if want_intermediates and index in tap_set:
                intermediates.append(x)
        return self.norm(x)


    def forward(
        self,
        x: torch.Tensor,
        token_order: torch.Tensor | None = None,
        token_organ: torch.Tensor | None = None,
        token_field: torch.Tensor | None = None,
        token_layout: dict[str, Any] | None = None,
        token_seq_idx: torch.Tensor | None = None,
        token_valid: torch.Tensor | None = None,
        features: torch.Tensor | None = None,
        return_tokens: bool = False,
        return_intermediates: bool = False,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """Encode a CT volume batch."""
        want_intermediates = return_intermediates and bool(self.feature_taps)
        if return_intermediates and not self.feature_taps:
            raise ValueError(
                "return_intermediates=True but the encoder has no feature_taps"
            )

        tokens, grid = self.patch_embed(
            x, token_layout=token_layout, features=features
        )
        check_finite("token embedding", tokens)
        report_stats("token embedding", tokens)
        watch("embedding out", tokens)
        self.report_once(tokens, grid, token_layout)
        tokens = self.add_pos_embed(tokens, grid, token_layout)
        valid = None if token_layout is None else token_layout["valid"]
        if token_order is not None:
            tokens = self.apply_token_order(tokens, token_order)
            if token_field is not None:
                token_field = self.apply_token_order(token_field, token_order)
            if valid is not None:
                valid = self.apply_token_order(valid, token_order)

        if token_seq_idx is not None and token_order is not None:
            raise ValueError(
                "token_seq_idx assumes raster order; a token permutation would "
                "leave its chunk ids addressing the wrong positions"
            )

        if token_valid is not None:
            if token_valid.shape != tokens.shape[:2]:
                raise ValueError(
                    f"token_valid has shape {tuple(token_valid.shape)} but the "
                    f"sequence is {tuple(tokens.shape[:2])}"
                )
            valid = token_valid

        if token_seq_idx is None and token_valid is not None:
            padding = ~token_valid.to(torch.bool)
            if bool(padding.any()):
                token_seq_idx = padding.to(torch.int32)

        tokens, token_organ = self.organ_inputs(
            tokens, token_organ, token_order, token_field
        )

        intermediates: list[torch.Tensor] = []
        normed = self._run_blocks(
            self.dropout(tokens),
            token_organ=token_organ,
            token_field=token_field,
            token_seq_idx=token_seq_idx,
            want_intermediates=want_intermediates,
            tap_set=frozenset(self.feature_taps),
            intermediates=intermediates,
        )
        check_finite("trunk tokens", normed)
        report_stats("trunk tokens", normed)
        watch("trunk out", normed)
        pooled = self.proj(self.aggregate(self.pool(normed), valid))

        if return_intermediates:
            return pooled, normed, intermediates
        if return_tokens:
            return pooled, normed
        return pooled
