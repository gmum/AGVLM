"""The one report string CT-CLIP's text tower contrasts against the scan."""

from __future__ import annotations

from typing import Any

__all__ = ["build_report", "study_reports"]


def build_report(report: str, sentences: list[str]) -> str:
    """The cleaned report, or the organ sentences when it has none."""
    if report and report.strip():
        return report.strip()
    if not sentences:
        raise ValueError("no report text to build a report from")
    return " ".join(sentences)


def study_reports(batch: dict[str, Any]) -> list[str]:
    """One report string per study in batch order."""
    reports: list[str] = []
    for study_id, text_input, report in zip(
        batch["study_id"],
        batch["text_input"],
        batch.get("report", [""] * len(batch["study_id"])),
        strict=True,
    ):
        sentences = [sentence for sentence in text_input.values() if sentence]
        try:
            reports.append(build_report(report, sentences))
        except ValueError as exc:
            raise ValueError(
                f"study {study_id} has neither a cleaned report nor an organ "
                "sentence to build text from"
            ) from exc
    return reports
