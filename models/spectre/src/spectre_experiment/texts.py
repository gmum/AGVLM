"""The one report string SPECTRE's SigLIP contrasts against the scan."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

__all__ = [
    "FINDINGS_PREFIX",
    "build_report",
    "study_reports",
]

FINDINGS_PREFIX = "Findings: "


def build_report(
    report: str,
    sentences: list[str],
    *,
    abnormal_sentences: Sequence[str] = (),
    drop_prob: float = 0.0,
) -> str:
    """The study's report, or one abnormal finding when the report is dropped."""
    if drop_prob > 0.0 and abnormal_sentences and random.random() < drop_prob:
        return FINDINGS_PREFIX + random.choice(list(abnormal_sentences))
    if report and report.strip():
        return FINDINGS_PREFIX + report.strip()
    if not sentences:
        raise ValueError("no report text to build a report from")
    return FINDINGS_PREFIX + " ".join(sentences)


def study_reports(
    batch: dict[str, Any], *, drop_prob: float = 0.0
) -> list[str]:
    """One report per study in batch order."""
    flags = batch.get("organ_abnormal_flags")
    reports: list[str] = []
    for index, (study_id, text_input, report) in enumerate(
        zip(
            batch["study_id"],
            batch["text_input"],
            batch.get("report", [""] * len(batch["study_id"])),
            strict=True,
        )
    ):
        organ_sentences = list(text_input.values())
        if not organ_sentences:
            raise ValueError(
                f"study {study_id} has no organ sentences to build text from"
            )
        abnormal: list[str] = []
        if flags is not None:
            abnormal = [
                text
                for (_, text), flag in zip(text_input.items(), flags[index])
                if bool(flag)
            ]
        reports.append(
            build_report(
                report,
                organ_sentences,
                abnormal_sentences=abnormal,
                drop_prob=drop_prob,
            )
        )
    return reports
