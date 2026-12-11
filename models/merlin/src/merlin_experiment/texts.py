"""Report strings Merlin contrasts against the scan."""

from __future__ import annotations

from typing import Any

from .sections import section_for, section_text

__all__ = ["build_full_report", "study_reports"]


def build_full_report(report: str, text_input: dict[str, str]) -> str:
    """The cleaned report, or the organ sentences when it has none."""
    if report and report.strip():
        return report.strip()
    if not text_input:
        raise ValueError("no report text to build a full report from")
    parts = [f"{organ}: {sentence}" for organ, sentence in text_input.items()]
    return " ".join(parts)


def study_reports(
    batch: dict[str, Any],
    *,
    split: bool,
    batch_idx: int = 0,
) -> list[str]:
    """One report string per study in batch order."""
    section = section_for(batch_idx) if split else ""
    reports: list[str] = []
    for study_id, text_input, report in zip(
        batch["study_id"],
        batch["text_input"],
        batch.get("report", [""] * len(batch["study_id"])),
        strict=True,
    ):
        if section and report.strip():
            text = section_text(report, section)
            if text:
                reports.append(f"{section}: {text}")
                continue
        try:
            reports.append(build_full_report(report, text_input))
        except ValueError as exc:
            raise ValueError(
                f"study {study_id} has neither a cleaned report nor an organ "
                "sentence to build text from"
            ) from exc
    return reports
