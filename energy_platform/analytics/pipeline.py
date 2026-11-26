"""The two analytics steps: retraining the forecaster and scoring finished buckets.

Both take `now` as an argument instead of reading the clock, and only look at what
existed at that moment, which lets `replay` run them over past data exactly the way
the worker would have run them live.
"""

import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from psycopg import Connection

from energy_platform.analytics import detection, forecasting
from energy_platform.config import Settings
from energy_platform.localtime import LocalCalendar, bucket_origin, floor_bucket
from energy_platform.storage import queries

log = logging.getLogger(__name__)

# A bucket is scored this long after it ends, so that samples still waiting in the
# node's upload buffer have arrived.
SETTLE_DELAY = timedelta(seconds=60)
# A bucket with fewer samples than this (node offline most of the time) is ignored.
MIN_SAMPLES = 10


def retrain_due(conn: Connection, circuit_id: int, settings: Settings, now: datetime) -> bool:
    last = queries.latest_run(conn, circuit_id, issued_by=now)
    return last is None or now - last["issued_at"] >= timedelta(hours=settings.retrain_hours)


def retrain(conn: Connection, circuit_id: int, settings: Settings, now: datetime) -> str:
    """Train on the last `training_days` and store a forecast for the next `horizon_hours`.

    Returns a one-line summary for the job log.
    """
    size = settings.bucket
    issued_at = floor_bucket(now, size, settings.local_timezone)
    window_start = issued_at - timedelta(days=settings.training_days)
    # Flagged buckets stay in the training data on purpose. Leaving them out looks tidy
    # but creates a feedback loop: a habit flagged once (a kettle at 5 p.m.) never enters
    # the model or the residual spread, so it gets flagged again every day.
    history = _bucket_means(conn, circuit_id, settings, window_start, issued_at)

    days = (history.index[-1] - history.index[0]) / timedelta(days=1) if len(history) > 1 else 0.0
    if days < settings.min_training_days:
        return f"waiting for history: {days:.1f} of {settings.min_training_days:g} days"

    target = pd.date_range(issued_at, issued_at + settings.horizon, freq=size, inclusive="left")
    result = forecasting.fit_and_forecast(history, target, LocalCalendar.from_settings(settings), size)
    run_id = queries.save_forecast_run(
        conn, circuit_id,
        issued_at=issued_at,
        train_from=history.index[0].to_pydatetime(),
        train_points=len(history),
        bucket_minutes=settings.bucket_minutes,
        fit_seconds=result.fit_seconds,
        expected=result.expected,
        scale=result.scale,
    )
    return f"run {run_id}: {len(history)} buckets over {days:.1f} days, fitted in {result.fit_seconds:.1f}s"


def score_new_buckets(conn: Connection, circuit_id: int, settings: Settings, now: datetime) -> str:
    """Score every finished bucket that has a forecast and hasn't been scored yet."""
    size = settings.bucket
    rules = detection.Rules.from_settings(settings)
    end = floor_bucket(now - SETTLE_DELAY, size, settings.local_timezone)

    last_scored = queries.last_scored_bucket(conn, circuit_id, before=end)
    if last_scored is None:
        start = queries.first_run_issued_at(conn, circuit_id)
        if start is None:
            return "no forecast yet"
    else:
        # Score a few buckets again as context: a run of elevated buckets that began
        # before the new ones may only now have become long enough to count.
        start = last_scored - (rules.sustained_buckets - 1) * size
    if start >= end:
        return "nothing new"

    actual = _bucket_means(conn, circuit_id, settings, start, end)
    forecast = queries.forecast_for(conn, circuit_id, start, end, settings.horizon)
    frame = detection.score(actual, forecast)
    if frame.empty:
        return "nothing new"
    frame["flagged"] = detection.flag(frame, size, rules)
    queries.save_scores(conn, circuit_id, frame)

    new = frame if last_scored is None else frame[frame.index > last_scored]
    return f"scored {len(new)} bucket(s), {int(new['flagged'].sum())} flagged"


def replay(conn: Connection, circuit_id: int, settings: Settings, start: datetime, end: datetime) -> None:
    """Run both steps over [start, end) as if the worker had been running at the time."""
    step = timedelta(hours=settings.retrain_hours)
    tz = ZoneInfo(settings.local_timezone)
    now = start
    while now < end:
        score_new_buckets(conn, circuit_id, settings, now)
        if retrain_due(conn, circuit_id, settings, now):
            log.info("%s  %s", now.astimezone(tz).strftime("%Y-%m-%d %H:%M"), retrain(conn, circuit_id, settings, now))
        now += step
    log.info("final scoring: %s", score_new_buckets(conn, circuit_id, settings, end))


def _bucket_means(conn: Connection, circuit_id: int, settings: Settings,
                  start: datetime, end: datetime) -> pd.Series:
    means = queries.bucket_means(
        conn, circuit_id, start, end, settings.bucket, bucket_origin(settings.local_timezone)
    )
    return means.loc[means["samples"] >= MIN_SAMPLES, "actual_a"]
