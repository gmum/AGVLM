"""The two texts one study contributes, in upstream's form."""

from __future__ import annotations

import random
from typing import Any

__all__ = [
    "REPORT_PREFIX",
    "SENTENCE_PREFIX",
    "StudyTexts",
    "build_report",
    "build_sentence",
    "study_texts",
]

SENTENCE_PREFIX = "This study shows: "
REPORT_PREFIX = "This study shows:"


class StudyTexts:
    """The per-study sentence and report lists, in batch order."""

    __slots__ = ("reports", "sentences")

    def __init__(self, sentences: list[str], reports: list[str]) -> None:
        self.sentences = sentences
        self.reports = reports


def build_sentence(sentences: list[str], shuffle: bool) -> str:
    """One of the study's sentences, behind upstream's prefix."""
    chosen = random.choice(sentences) if shuffle else sentences[0]
    return SENTENCE_PREFIX + chosen


def build_report(report: str, sentences: list[str]) -> str:
    """The study's report, behind upstream's prefix."""
    if report and report.strip():
        return REPORT_PREFIX + report.strip()
    if not sentences:
        raise ValueError("no report text to build a report from")
    return REPORT_PREFIX + " ".join(sentences)


def study_texts(batch: dict[str, Any], shuffle: bool) -> StudyTexts:
    """The sentence and report of every study in a batch."""
    sentences: list[str] = []
    reports: list[str] = []
    for study_id, text_input, report in zip(
        batch["study_id"],
        batch["text_input"],
        batch.get("report", [""] * len(batch["study_id"])),
        strict=True,
    ):
        organ_sentences = list(text_input.values())
        if not organ_sentences:
            raise ValueError(f"study {study_id} has no organ sentences to build text from")
        sentences.append(build_sentence(organ_sentences, shuffle))
        reports.append(build_report(report, organ_sentences))
    return StudyTexts(sentences, reports)
