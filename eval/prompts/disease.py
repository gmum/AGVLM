"""Disease prompt ensembles, scored as a presence/absence margin."""

from __future__ import annotations

PRESENCE_TEMPLATES: list[str] = [
    "There is {disease}",
    "Evidence of {disease}",
    "Stable {disease}",
    "Partial {disease}",
]

ABSENCE_TEMPLATES: list[str] = [
    "No {disease}",
    "No evidence of {disease}",
    "Absence of {disease}",
    "There is no {disease}",
]


def _humanize(disease: str) -> str:
    """Convert a snake_case CSV column into a natural clinical phrase."""
    return disease.strip().replace("_", " ")


def presence_prompts(disease: str) -> list[str]:
    """Return the presence prompt ensemble for *disease*."""
    name = _humanize(disease)
    return [t.format(disease=name) for t in PRESENCE_TEMPLATES]


def absence_prompts(disease: str) -> list[str]:
    """Return the absence prompt ensemble for *disease*."""
    name = _humanize(disease)
    return [t.format(disease=name) for t in ABSENCE_TEMPLATES]


def prompts_for(disease: str) -> tuple[list[str], list[str]]:
    """Return ``(presence_prompts, absence_prompts)`` for *disease*."""
    return presence_prompts(disease), absence_prompts(disease)
