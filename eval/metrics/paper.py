"""Paper aggregation: macro mean over the fixed panel."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

from eval.labels.panels import in_panel, key


def panel_summary(rows: Sequence[dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    for evaluation, short in (("abnormality", "abnormality"), ("disease", "disease")):
        units: dict[str, float] = {}
        for row in rows:
            if row.get("evaluation") != evaluation:
                continue
            if not in_panel(evaluation, row.get("unit", "")):
                continue
            auc = row.get("auc")
            if auc is None or not math.isfinite(float(auc)):
                continue
            unit = key(row["unit"])
            units[unit] = float(auc)
        values = list(units.values())
        out[f"mean_auc_{short}"] = (
            100.0 * statistics.mean(values) if values else float("nan")
        )
    return out
