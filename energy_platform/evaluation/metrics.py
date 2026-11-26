"""Forecast error measures and event-level detection measures."""

from dataclasses import dataclass
from datetime import timedelta

import numpy as np


def mae(actual, predicted) -> float:
    return float(np.mean(np.abs(np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float))))


def rmse(actual, predicted) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)) ** 2)))


def mape(actual, predicted, min_actual: float = 0.05) -> tuple[float, int]:
    """Mean absolute percentage error, over points where |actual| >= min_actual.

    A percentage of (almost) zero is meaningless, and a circuit that is fully off at
    night would otherwise dominate the result, so those points are left out. Returns the
    error in percent and the number of points it was computed on.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    keep = np.abs(actual) >= min_actual
    if not keep.any():
        return float("nan"), 0
    error = np.abs((actual[keep] - predicted[keep]) / actual[keep])
    return float(np.mean(error) * 100), int(keep.sum())


@dataclass(frozen=True)
class DetectionScore:
    detections: int
    correct_detections: int
    events: int
    found_events: int

    @property
    def precision(self) -> float:
        return self.correct_detections / self.detections if self.detections else float("nan")

    @property
    def recall(self) -> float:
        return self.found_events / self.events if self.events else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r > 0 else float("nan")


def match_events(detected: list[tuple], truth: list[tuple], tolerance: timedelta) -> DetectionScore:
    """Compare detected (start, end) intervals with controlled events, event by event.

    A detection is correct if it overlaps a controlled event; a controlled event counts
    as found if any detection overlaps it. Controlled events are widened by `tolerance`
    on both sides, since switching times rarely fall on bucket boundaries.
    """
    widened = [(start - tolerance, end + tolerance) for start, end in truth]

    def overlaps(a, b) -> bool:
        return a[0] < b[1] and b[0] < a[1]

    correct = sum(any(overlaps(d, t) for t in widened) for d in detected)
    found = sum(any(overlaps(d, t) for d in detected) for t in widened)
    return DetectionScore(len(detected), correct, len(truth), found)
