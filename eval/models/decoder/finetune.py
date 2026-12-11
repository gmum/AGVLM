"""Vision-only unfreeze + state-dict helpers for decoder evaluation."""

from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)

__all__ = ["DecoderFinetuneMixin"]


class DecoderFinetuneMixin:
    """Mixin for adapters that expose :meth:`vision_modules`."""

    name: str

    def vision_modules(self) -> tuple[torch.nn.Module, ...]:  # pragma: no cover - interface
        raise NotImplementedError

    def prepare_for_decoder_finetune(self) -> None:
        """Unfreeze vision modules only; keep the text tower frozen."""
        self.model.train()  # type: ignore[attr-defined]
        self.model.requires_grad_(False)  # type: ignore[attr-defined]
        for module in self.vision_modules():
            module.requires_grad_(True)
        logger.info(
            "%s: decoder finetune - vision unfrozen (%d modules), text frozen",
            self.name,
            len(self.vision_modules()),
        )

    def vision_state_dict(self) -> dict[str, Any]:
        """State dict of vision modules only (for eval-decoder checkpoints)."""
        out: dict[str, Any] = {}
        for index, module in enumerate(self.vision_modules()):
            for key, value in module.state_dict().items():
                out[f"{index}.{key}"] = value
        return out

    def load_vision_state_dict(self, state: dict[str, Any]) -> None:
        """Restore :meth:`vision_state_dict` into the vision modules."""
        modules = self.vision_modules()
        buckets: dict[int, dict[str, Any]] = {}
        for key, value in state.items():
            prefix, _, name = key.partition(".")
            buckets.setdefault(int(prefix), {})[name] = value
        for index, module in enumerate(modules):
            if index in buckets:
                module.load_state_dict(buckets[index])
