"""Choosing the preprocessing chain for a sample's label space."""

from __future__ import annotations

from typing import Any

from eval.contracts.dataset import StudySample

__all__ = ["LabelSpaceMixin"]


class LabelSpaceMixin:
    """Adds ``_preprocessor_for(sample)`` to an adapter."""

    organ_set: Any = None
    _transform: Any
    run_config: Any

    def _run_label_space(self) -> str | None:
        organ_set = getattr(self, "organ_set", None)
        if organ_set is not None:
            return getattr(organ_set, "name", None)
        crop_fg = getattr(getattr(self, "run_config", None), "data", None)
        crop_fg = getattr(crop_fg, "crop_fg", None)
        return getattr(crop_fg, "organ_set", None)

    def _preprocessor_for(self, sample: StudySample) -> Any:
        space = sample.label_space
        if not space or space == self._run_label_space():
            return self._transform
        cache = self.__dict__.setdefault("_label_transforms", {})
        if space not in cache:
            from eval.harness.preprocess import build_label_preprocessor

            cache[space] = build_label_preprocessor(self.run_config, space)
        return cache[space]
