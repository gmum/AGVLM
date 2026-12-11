"""Black-box encoder VLM contract for the evaluation harness."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F

from eval.contracts.dataset import StudySample

CAP_TEXT = "text"
CAP_ORGAN = "organ"
CAP_SCAN = "scan"
CAP_TOKENS = "tokens"


@dataclass
class OrganFeatures:
    embeds: torch.Tensor
    present: torch.Tensor
    organ_names: tuple[str, ...]
    scan_embeds: torch.Tensor | None = None
    kind: Literal["organ"] = "organ"


@dataclass
class ScanFeatures:
    embeds: torch.Tensor
    kind: Literal["scan"] = "scan"


@dataclass
class TokenFeatures:
    """Dense per-token features and the geometry needed to put them back."""

    tokens: torch.Tensor
    grid: tuple[int, int, int] | None = None
    valid: torch.Tensor | None = None
    centers: torch.Tensor | None = None
    extents: torch.Tensor | None = None
    volume_shape: tuple[int, int, int] | None = None
    patch_size: tuple[int, int, int] | None = None
    kind: Literal["tokens"] = "tokens"


VisionFeatures = OrganFeatures | ScanFeatures | TokenFeatures


@dataclass
class PreprocessedBatch:
    """Model-owned tensors for one study, ready to stack into a batch."""

    study_id: str
    image: torch.Tensor
    seg: torch.Tensor | None = None
    token_order: torch.Tensor | None = None
    extra: dict[str, Any] | None = None


def mean_present(embeds: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """Renormalised mean over present organ embeddings; zeros if none present."""
    weights = present.to(embeds.dtype).unsqueeze(-1)
    summed = (embeds * weights).sum(dim=1)
    counts = weights.sum(dim=1).clamp(min=1.0)
    empty = present.any(dim=1).logical_not()
    out = F.normalize(summed / counts, dim=-1)
    return torch.where(empty.unsqueeze(-1), torch.zeros_like(out), out)


def organ_presence(seg: torch.Tensor, num_organs: int) -> torch.Tensor:
    """``(B, O)`` bool: organ ``k`` occupies any voxel of this study."""
    present = torch.zeros(
        seg.shape[0], num_organs, dtype=torch.bool, device=seg.device
    )
    for organ_id in range(num_organs):
        present[:, organ_id] = seg.eq(organ_id + 1).any(dim=(1, 2, 3))
    return present


class EncoderVLM(ABC):
    """Frozen encoder VLM adapter."""

    name: str
    checkpoint: Path | None
    capabilities: frozenset[str]
    device: torch.device
    logit_scale: float = 1.0

    @abstractmethod
    def preprocess(self, sample: StudySample) -> PreprocessedBatch:
        """Model-specific CT/mask transforms for one study."""

    @abstractmethod
    def encode_vision(self, batch: dict[str, Any]) -> VisionFeatures:
        """Encode a collated batch into organ or scan embeddings."""

    def encode_tokens(self, batch: dict[str, Any]) -> TokenFeatures:
        """Dense token map for linear-probe segmentation."""
        raise NotImplementedError(f"{self.name} does not expose dense tokens")

    @abstractmethod
    def encode_text(self, prompts: Sequence[str]) -> torch.Tensor:
        """L2-normalised text embeddings ``(N, D)``."""

    def render_prompt(self, organ: str, prompt: str) -> str:
        """The finding prompt as this arm's text tower was trained to read it."""
        return prompt

    def render_disease_prompt(self, prompt: str) -> str:
        """The disease prompt as this arm's text tower was trained to read it."""
        return prompt
        raise NotImplementedError(f"{self.name} does not expose text encoding")

    def pool_scan(self, features: VisionFeatures) -> torch.Tensor:
        """Whole-scan embedding ``(B, D)``."""
        if isinstance(features, ScanFeatures):
            return features.embeds
        if isinstance(features, OrganFeatures):
            if features.scan_embeds is not None:
                return features.scan_embeds
            return mean_present(features.embeds, features.present)
        raise TypeError(f"cannot pool_scan from {type(features).__name__}")

    def pool_organs(
        self,
        features: OrganFeatures,
        organ_names: Sequence[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean of named organs; returns ``(B, D)`` and a ``(B,)`` validity mask."""
        index = {name: i for i, name in enumerate(features.organ_names)}
        cols = [index[name] for name in organ_names if name in index]
        if len(cols) != len(organ_names):
            missing = [n for n in organ_names if n not in index]
            raise KeyError(f"{self.name}: organs not in vocabulary: {missing}")
        view = features.embeds[:, cols]
        keep = features.present[:, cols]
        valid = keep.all(dim=1)
        pooled = mean_present(view, keep)
        pooled = torch.where(valid.unsqueeze(-1), pooled, torch.zeros_like(pooled))
        return pooled, valid

    def vision_modules(self) -> tuple[torch.nn.Module, ...]:
        """The non-text modules that make up the inference vision path."""
        module = getattr(self, "model", None)
        return (module,) if isinstance(module, torch.nn.Module) else ()

    def has(self, *caps: str) -> bool:
        return all(cap in self.capabilities for cap in caps)
