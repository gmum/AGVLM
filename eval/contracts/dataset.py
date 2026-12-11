"""Dataset contract for the evaluation harness."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class StudySample:
    study_id: str
    ct_path: Path
    mask_path: Path | None = None
    abnormality: dict[str, int] = field(default_factory=dict)
    disease: dict[str, int] = field(default_factory=dict)
    label_space: str | None = None


class EvalDataset(ABC):
    """A named cohort split that yields studies with labels."""

    name: str
    split: str

    @abstractmethod
    def studies(self) -> Sequence[StudySample]:
        """All studies in this split, in deterministic order."""

    def iter_studies(self) -> Iterator[StudySample]:
        yield from self.studies()

    def __len__(self) -> int:
        return len(self.studies())
