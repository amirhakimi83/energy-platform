"""Anomaly detection quality (proposal section 4-2): precision and recall against the
controlled events, over a range of thresholds.

The worker keeps the z-score of every bucket, so the rules can be applied again with
other thresholds without retraining anything. The spike and sustained thresholds move
together, keeping the ratio between them that the current settings use.
"""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pandas as pd

from energy_platform.analytics import detection
from energy_platform.evaluation import metrics

LEVELS = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)


def sweep(scores: pd.DataFrame, truth: list[tuple], bucket: timedelta, base: detection.Rules,
          levels=LEVELS) -> pd.DataFrame:
    """One row per threshold level; `current` marks the level in use."""
    ratio = base.spike_z / base.sustained_z
    rows = []
    for level in sorted(set(levels) | {base.sustained_z}):
        rules = replace(base, sustained_z=level, spike_z=round(level * ratio, 2))
        flagged = detection.flag(scores, bucket, rules)
        events = detection.group_events(scores.assign(flagged=flagged), bucket, rules.sustained_buckets)
        result = metrics.match_events([(e.start, e.end) for e in events], truth, tolerance=bucket)
        rows.append({
            "sustained_z": level,
            "spike_z": rules.spike_z,
            "detections": result.detections,
            "correct": result.correct_detections,
            "events": result.events,
            "found": result.found_events,
            "precision": result.precision,
            "recall": result.recall,
            "f1": result.f1,
            "current": level == base.sustained_z,
        })
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(table["sustained_z"], table["precision"], marker="o", label="precision")
    ax.plot(table["sustained_z"], table["recall"], marker="s", label="recall")
    current = table.loc[table["current"], "sustained_z"]
    if len(current):
        ax.axvline(current.iloc[0], color="gray", linestyle=":", label="current setting")
    ax.set_xlabel("sustained-rule threshold (z); the spike threshold scales with it")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
