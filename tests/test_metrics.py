import math

import pandas as pd
import pytest

from energy_platform.evaluation.metrics import mae, mape, match_events, rmse

T0 = pd.Timestamp("2026-11-01", tz="UTC")
HOUR = pd.Timedelta(hours=1)


def test_forecast_errors():
    assert mae([1, 2, 3], [1, 2, 5]) == pytest.approx(2 / 3)
    assert rmse([1, 2, 3], [1, 2, 5]) == pytest.approx(math.sqrt(4 / 3))


def test_mape_leaves_out_points_near_zero():
    value, used = mape([0.0, 1.0, 2.0], [0.5, 1.5, 2.0], min_actual=0.05)
    assert used == 2
    assert value == pytest.approx(25.0)


def test_precision_and_recall_count_events_not_buckets():
    truth = [(T0, T0 + HOUR), (T0 + 5 * HOUR, T0 + 6 * HOUR)]
    detected = [(T0 + 0.5 * HOUR, T0 + 2 * HOUR), (T0 + 10 * HOUR, T0 + 11 * HOUR)]
    result = match_events(detected, truth, tolerance=pd.Timedelta(minutes=15))
    assert (result.precision, result.recall) == (0.5, 0.5)


def test_a_detection_just_after_the_event_counts_within_tolerance():
    truth = [(T0, T0 + HOUR)]
    detected = [(T0 + HOUR + pd.Timedelta(minutes=10), T0 + 2 * HOUR)]
    assert match_events(detected, truth, tolerance=pd.Timedelta(minutes=15)).recall == 1.0
    assert match_events(detected, truth, tolerance=pd.Timedelta(0)).recall == 0.0


def test_no_detections_means_undefined_precision():
    result = match_events([], [(T0, T0 + HOUR)], tolerance=pd.Timedelta(0))
    assert math.isnan(result.precision)
    assert result.recall == 0.0
