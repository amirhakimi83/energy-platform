from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from energy_platform.analytics.detection import Rules, flag, group_events, score

BUCKET = timedelta(minutes=15)
RULES = Rules(spike_z=4.0, sustained_z=2.5, sustained_buckets=3, min_excess_a=0.1)


def buckets(z_values, scale=0.2):
    """Consecutive buckets forecast at 1 A whose actual values give the requested z."""
    index = pd.date_range("2026-11-01", periods=len(z_values), freq=BUCKET, tz="UTC")
    z = np.asarray(z_values, dtype=float)
    return pd.DataFrame({"actual_a": 1.0 + z * scale, "expected_a": 1.0, "scale_a": scale, "z": z}, index=index)


def test_one_large_bucket_is_a_spike():
    assert flag(buckets([0, 0, 5, 0, 0]), BUCKET, RULES).tolist() == [False, False, True, False, False]


def test_three_elevated_buckets_in_a_row_are_sustained():
    assert flag(buckets([0, 3, 3, 3, 0]), BUCKET, RULES).tolist() == [False, True, True, True, False]


def test_two_elevated_buckets_are_not_enough():
    assert not flag(buckets([0, 3, 3, 0, 3, 3, 0]), BUCKET, RULES).any()


def test_a_missing_bucket_breaks_the_run():
    data = buckets([3, 3, 3, 3, 3])
    assert not flag(data.drop(index=data.index[2]), BUCKET, RULES).any()


def test_a_tiny_excess_is_ignored_whatever_the_z():
    assert not flag(buckets([50, 50, 50], scale=0.001), BUCKET, RULES).any()


def test_using_less_than_forecast_is_not_an_anomaly():
    assert not flag(buckets([-6, -6, -6, -6]), BUCKET, RULES).any()


def test_events_group_consecutive_flagged_buckets():
    data = buckets([0, 5, 0, 3, 3, 3, 3, 0])
    data["flagged"] = flag(data, BUCKET, RULES)
    spike, sustained = group_events(data, BUCKET, RULES.sustained_buckets)

    assert spike.kind == "spike"
    assert (spike.start, spike.end) == (data.index[1], data.index[2])
    assert spike.peak_z == 5

    assert sustained.kind == "sustained"
    assert sustained.end - sustained.start == 4 * BUCKET
    # four buckets, 0.6 A above the forecast, a quarter of an hour each
    assert sustained.excess_ah == pytest.approx(0.6)


def test_score_uses_buckets_that_have_both_a_measurement_and_a_forecast():
    index = pd.date_range("2026-11-01", periods=3, freq=BUCKET, tz="UTC")
    forecast = pd.DataFrame({"run_id": 1, "expected_a": [1.0, 1.0, 1.0], "scale_a": [0.5, 0.5, 0.5]}, index=index)
    actual = pd.Series([2.0, 0.5], index=index[:2])
    scored = score(actual, forecast)
    assert scored.index.equals(index[:2])
    assert scored["z"].tolist() == [2.0, -1.0]
