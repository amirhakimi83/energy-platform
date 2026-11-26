"""Short-term forecast of a circuit's mean current per bucket, using Prophet, together
with the usual size of the forecast error that the anomaly detector measures against.

Prophet models the series as trend + seasonal components (Fourier series), copes with
missing data without any imputation - the sensing node does go offline sometimes - and
needs very little tuning [Taylor & Letham, 2018]. The model works in local wall-clock
time, since that is the clock the household lives by.
"""

import logging
import time
from dataclasses import dataclass
from datetime import timedelta
from statistics import NormalDist

import numpy as np
import pandas as pd

from energy_platform.localtime import LocalCalendar

logging.getLogger("prophet.plot").disabled = True  # complains about plotly on import
from prophet import Prophet  # noqa: E402

# cmdstanpy logs two INFO lines for every fit, and installs its own console handler
# unless the logger already has one. Give it a do-nothing handler and raise the level.
_stan_log = logging.getLogger("cmdstanpy")
_stan_log.addHandler(logging.NullHandler())
_stan_log.setLevel(logging.WARNING)

# With less history than this the data holds only one or two days off, too few to learn
# a separate daily profile for them.
SPLIT_PROFILE_MIN_DAYS = 14
# Residuals within this many minutes of a time of day describe the spread at that time.
SPREAD_WINDOW_MINUTES = 90
# A habit seen on at least a quarter of the days counts as normal (see spread_profile).
PEAK_QUANTILE = 0.75
MIN_DAYS_PER_PROFILE = 3
MIN_SCALE_A = 0.02
_EPOCH = pd.Timestamp("2000-01-01")


@dataclass
class Forecast:
    expected: pd.Series  # amperes, indexed by UTC bucket start
    scale: pd.Series  # usual forecast error for each bucket, amperes
    fit_seconds: float


def fit_and_forecast(history: pd.Series, target: pd.DatetimeIndex, calendar: LocalCalendar,
                     bucket: timedelta) -> Forecast:
    """Fit on `history` (mean current per bucket, UTC index) and forecast `target` buckets."""
    split_days_off = history.index[-1] - history.index[0] >= pd.Timedelta(days=SPLIT_PROFILE_MIN_DAYS)
    model = _new_model(split_days_off)

    train = _features(history.index, calendar)
    train["y"] = history.to_numpy()
    started = time.perf_counter()
    model.fit(train)
    fit_seconds = time.perf_counter() - started
    residuals = train["y"].to_numpy() - model.predict(train)["yhat"].to_numpy()

    future = _features(target, calendar)
    expected = np.clip(model.predict(future)["yhat"].to_numpy(), 0, None)
    scale = _expected_spread(residuals, train, future, int(bucket / timedelta(minutes=1)), split_days_off)
    return Forecast(
        expected=pd.Series(expected, index=target, name="expected_a"),
        scale=pd.Series(scale, index=target, name="scale_a"),
        fit_seconds=fit_seconds,
    )


def spread_profile(residuals: np.ndarray, local_times: pd.Series, slot_minutes: int) -> np.ndarray:
    """Usual size of the forecast error at each time of day, one value per slot from midnight.

    The error at 9 p.m., when the kettle, TV and lights come and go, is many times the
    error at 4 a.m., when only the fridge runs, so the spread is estimated per time of
    day. For each slot, every training day contributes its largest residual within 90
    minutes of that time - its daily peak. The spread is the upper quartile of the daily
    peaks, rescaled so that for plain Gaussian noise it equals the standard deviation.

    Working with daily peaks rather than all residuals is what keeps false alarms down:
    a habit that happens on most days (the kettle at about five) raises most daily peaks
    and is treated as normal, while an appliance left on during a single night raises
    one peak out of 28 and barely changes the spread at all.
    """
    minutes = ((local_times - _EPOCH) // pd.Timedelta(minutes=1)).to_numpy()
    minute_of_day = minutes % 1440
    per_window = 2 * (SPREAD_WINDOW_MINUTES // slot_minutes) + 1
    # The PEAK_QUANTILE-quantile of the maximum of n independent N(0, s^2) values is s times this.
    gaussian_peak = NormalDist().inv_cdf(PEAK_QUANTILE ** (1 / per_window))

    profile = np.full(1440 // slot_minutes, np.nan)
    for i, slot in enumerate(range(0, 1440, slot_minutes)):
        near = np.abs((minute_of_day - slot + 720) % 1440 - 720) <= SPREAD_WINDOW_MINUTES
        if not near.any():
            continue
        # Days are counted from 12 hours before the slot, so a window that crosses
        # midnight still belongs to a single day.
        day = (minutes[near] - slot + 720) // 1440
        peaks = pd.Series(residuals[near]).groupby(day).max().to_numpy()
        profile[i] = (np.quantile(peaks, PEAK_QUANTILE) - np.median(residuals[near])) / gaussian_peak
    if np.isnan(profile).any():  # times of day the node never reported
        profile[np.isnan(profile)] = np.nanmedian(profile)
    return np.maximum(profile, MIN_SCALE_A)


def _expected_spread(residuals: np.ndarray, train: pd.DataFrame, future: pd.DataFrame,
                     slot_minutes: int, split_days_off: bool) -> np.ndarray:
    """Spread for each future bucket. When the model has a separate daily profile for days
    off, they get a separate spread profile too: a Friday morning at home is far busier
    than a work-day morning in an empty flat."""
    slots = _minute_of_day(future["ds"]) // slot_minutes
    pooled = spread_profile(residuals, train["ds"], slot_minutes)
    if not split_days_off:
        return pooled[slots]

    result = np.empty(len(future))
    for off_day in (False, True):
        in_train = (train["off_day"] == off_day).to_numpy()
        in_future = (future["off_day"] == off_day).to_numpy()
        days = train.loc[in_train, "ds"].dt.normalize().nunique()
        profile = pooled
        if days >= MIN_DAYS_PER_PROFILE:
            profile = spread_profile(residuals[in_train], train.loc[in_train, "ds"], slot_minutes)
        result[in_future] = profile[slots[in_future]]
    return result


def _minute_of_day(local: pd.Series) -> np.ndarray:
    return (local.dt.hour * 60 + local.dt.minute).to_numpy()


def _new_model(split_days_off: bool) -> Prophet:
    model = Prophet(
        growth="linear",
        yearly_seasonality=False,
        weekly_seasonality=3 if split_days_off else False,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        # Prophet's intervals assume the same noise at every hour, which is far from true
        # here; the detector uses spread_profile instead, so skip the sampling.
        uncertainty_samples=0,
    )
    if split_days_off:
        # A day off differs from a work day in shape, not just by an offset (people are
        # home at noon), so each gets its own daily profile.
        model.add_seasonality("daily_work", period=1, fourier_order=10, condition_name="work_day")
        model.add_seasonality("daily_off", period=1, fourier_order=6, condition_name="off_day")
    else:
        model.add_seasonality("daily", period=1, fourier_order=10)
    return model


def _features(index: pd.DatetimeIndex, calendar: LocalCalendar) -> pd.DataFrame:
    local = calendar.to_local(index)
    off_day = calendar.off_day_mask(local)
    return pd.DataFrame({"ds": local, "off_day": off_day, "work_day": ~off_day})
