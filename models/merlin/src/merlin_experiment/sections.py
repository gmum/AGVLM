"""The paper's anatomical sections and their sentence-level keyword match."""

from __future__ import annotations

import re

__all__ = ["SECTION_NAMES", "section_for", "section_text", "split_report"]

SECTION_NAMES: tuple[str, ...] = (
    "lower thorax",
    "liver",
    "gallbladder",
    "spleen",
    "pancreas",
    "adrenal glands",
    "kidneys",
    "bowel",
    "peritoneum",
    "pelvic",
    "circulatory",
    "lymph nodes",
    "musculoskeletal",
)

_PATTERNS: dict[str, re.Pattern[str]] = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, pattern in {
        "lower thorax": r"lower thorax|lower chest|lung bases?",
        "liver": r"\bliver\b|biliary",
        "gallbladder": r"gall ?bladder",
        "spleen": r"\bspleen\b|splenic",
        "pancreas": r"pancrea",
        "adrenal glands": r"adrenal",
        "kidneys": r"\bkidneys?\b|\brenal\b|ureter",
        "bowel": r"bowel|gastrointestinal|\bgi\b|mesenter",
        "peritoneum": r"peritoneal|peritoneum|abdominal wall|free fluid|ascites",
        "pelvic": r"pelvic|pelvis|\bbladder\b|prostate|uterus|ovar",
        "circulatory": r"vasculature|vascular|vessels?|\baorta\b|artery|arteries|vein|venous",
        "lymph nodes": r"lymph",
        "musculoskeletal": r"musculoskelet|osseous|\bbones?\b|spine|vertebra|degenerative",
    }.items()
}

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def section_for(batch_idx: int) -> str:
    """The section a split step presents, rotating every other batch."""
    return SECTION_NAMES[(batch_idx // 2) % len(SECTION_NAMES)]


def split_report(report: str) -> dict[str, str]:
    """``section -> its sentences`` for one cleaned report."""
    buckets: dict[str, list[str]] = {name: [] for name in SECTION_NAMES}
    for sentence in _SENTENCE.split(report.strip()):
        sentence = sentence.strip()
        if not sentence:
            continue
        for name in SECTION_NAMES:
            if _PATTERNS[name].search(sentence):
                buckets[name].append(sentence)
                break
    return {name: " ".join(parts) for name, parts in buckets.items()}


def section_text(report: str, section: str) -> str:
    'The chosen section\'s text, or ``""`` when the report says nothing for it.'
    return split_report(report).get(section, "")
