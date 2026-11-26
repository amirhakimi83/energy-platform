"""Anomaly detection on forecast residuals.

Every finished bucket gets a score

    z = (actual - expected) / scale

where `expected` is the forecast for that bucket and `scale` is the usual size of the
forecast error at that time of day (see forecasting.spread_profile). Two rules, in the
spirit of the Western Electric rules from statistical process control, then decide
which buckets are abnormal:

* spike: one bucket with z >= spike_z, e.g. a heater switched on at an odd time;
* sustained: `sustained_buckets` or more consecutive buckets with z >= sustained_z,
  e.g. a load left running through the night.

Both rules also require the bucket to be at least `min_excess_a` above the forecast, so
a very quiet circuit (tiny scale) doesn't raise an alarm over a phone charger. Only
consumption above the forecast counts; using less than expected is not reported.
"""

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Rules:
    spike_z: float = 4.0
    sustained_z: float = 2.5
    sustained_buckets: int = 3
    min_excess_a: float = 0.1

    @classmethod
    def from_settings(cls, settings) -> "Rules":
        return cls(
            spike_z=settings.spike_z,
            sustained_z=settings.sustained_z,
            sustained_buckets=settings.sustained_buckets,
            min_excess_a=settings.min_excess_a,
        )


@dataclass(frozen=True)
class Event:
    start: pd.Timestamp
    end: pd.Timestamp  # end of the last flagged bucket
    kind: str  # "spike" or "sustained"
    peak_z: float
    excess_ah: float  # charge drawn above the forecast; multiplied by the voltage it is energy


def score(actual: pd.Series, forecast: pd.DataFrame) -> pd.DataFrame:
    """Join bucket means with the forecast (run_id, expected_a, scale_a) and compute z."""
    frame = forecast[["run_id", "expected_a", "scale_a"]].join(actual.rename("actual_a"), how="inner")
    frame["z"] = (frame["actual_a"] - frame["expected_a"]) / frame["scale_a"]
    return frame


def flag(frame: pd.DataFrame, size: timedelta, rules: Rules) -> pd.Series:
    """Which buckets of `frame` (actual_a, expected_a, z) break a rule."""
    if frame.empty:
        return pd.Series(False, index=frame.index, dtype=bool)

    # "Consecutive" has to mean consecutive in time, so missing buckets become gaps.
    grid = pd.date_range(frame.index[0], frame.index[-1], freq=size)
    z = frame["z"].reindex(grid).to_numpy()
    excess = (frame["actual_a"] - frame["expected_a"]).reindex(grid).to_numpy()

    big_enough = excess >= rules.min_excess_a  # NaN compares as False
    spike = big_enough & (z >= rules.spike_z)
    elevated = big_enough & (z >= rules.sustained_z)
    flagged = spike | _part_of_long_run(elevated, rules.sustained_buckets)
    return pd.Series(flagged, index=grid).reindex(frame.index).astype(bool)


def _part_of_long_run(mask: np.ndarray, min_length: int) -> np.ndarray:
    """True where `mask` belongs to a run of at least `min_length` consecutive Trues."""
    result = np.zeros(len(mask), dtype=bool)
    run_start = None
    for i, value in enumerate(np.append(mask, False)):
        if value and run_start is None:
            run_start = i
        elif not value and run_start is not None:
            if i - run_start >= min_length:
                result[run_start:i] = True
            run_start = None
    return result


def group_events(frame: pd.DataFrame, size: timedelta, sustained_buckets: int) -> list[Event]:
    """Turn runs of consecutive flagged buckets into events, oldest first."""
    flagged = frame[frame["flagged"]]
    if flagged.empty:
        return []

    starts_new_event = flagged.index.to_series().diff() != size
    events = []
    for _, group in flagged.groupby(starts_new_event.cumsum().to_numpy()):
        excess = (group["actual_a"] - group["expected_a"]).clip(lower=0)
        events.append(Event(
            start=group.index[0],
            end=group.index[-1] + size,
            kind="sustained" if len(group) >= sustained_buckets else "spike",
            peak_z=float(group["z"].max()),
            excess_ah=float(excess.sum()) * (size / timedelta(hours=1)),
        ))
    return events
