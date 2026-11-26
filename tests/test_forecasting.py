from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from energy_platform.analytics import forecasting
from energy_platform.localtime import LocalCalendar

CALENDAR = LocalCalendar("Asia/Tehran", frozenset({4}), "")
SLOT = 15


def local_times(days: int) -> pd.Series:
    return pd.Series(pd.date_range("2026-10-01", periods=days * 96, freq="15min"))


def test_spread_of_plain_noise_is_its_standard_deviation():
    times = local_times(28)
    residuals = np.random.default_rng(0).normal(0, 0.2, len(times))
    profile = forecasting.spread_profile(residuals, times, SLOT)
    assert len(profile) == 96
    assert np.median(profile) == pytest.approx(0.2, rel=0.15)


def test_a_daily_habit_widens_the_spread_but_one_odd_night_does_not():
    times = local_times(28)
    residuals = np.random.default_rng(1).normal(0, 0.1, len(times))
    minute = (times.dt.hour * 60 + times.dt.minute).to_numpy()
    day = (times - times[0]).dt.days.to_numpy()
    residuals[(minute == 17 * 60) & (day % 4 != 0)] += 2.0  # kettle at five, three days in four
    residuals[(minute >= 120) & (minute < 240) & (day == 10)] += 2.0  # heater left on, one night

    profile = forecasting.spread_profile(residuals, times, SLOT)
    assert profile[17 * 4] > 0.6
    assert profile[3 * 4] < 0.15


@pytest.mark.slow
def test_forecast_follows_the_daily_pattern():
    index = pd.date_range("2026-10-01", periods=21 * 96, freq="15min", tz="UTC")
    local = CALENDAR.to_local(index)

    def pattern(local_index):
        hours = (local_index.hour + local_index.minute / 60).to_numpy()
        return 0.3 + 1.2 * np.exp(-((hours - 20.5) ** 2) / 3)

    noise = np.random.default_rng(2).normal(0, 0.05, len(index))
    history = pd.Series(pattern(local) + noise, index=index)
    target = pd.date_range(index[-1] + timedelta(minutes=15), periods=96, freq="15min")

    result = forecasting.fit_and_forecast(history, target, CALENDAR, timedelta(minutes=15))

    assert result.expected.index.equals(target)
    assert np.abs(result.expected.to_numpy() - pattern(CALENDAR.to_local(target))).mean() < 0.08
    assert (result.scale > 0).all()
