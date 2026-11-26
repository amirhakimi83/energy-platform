"""Analytics worker: scores every finished bucket and retrains the forecaster on schedule.

It wakes up shortly after each bucket boundary. Each job execution is written to
job_runs, which is what the health endpoint and the stability report look at.
"""

import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone

import psycopg

from energy_platform.analytics import pipeline
from energy_platform.config import Settings
from energy_platform.localtime import floor_bucket
from energy_platform.storage import db, queries

log = logging.getLogger(__name__)


def run_forever(settings: Settings) -> None:
    log.info(
        "worker started: %d-minute buckets, retraining every %d h on %d days",
        settings.bucket_minutes, settings.retrain_hours, settings.training_days,
    )
    while True:
        now = datetime.now(timezone.utc)
        try:
            with db.connect(settings.database_url) as conn:
                for circuit in queries.list_circuits(conn):
                    run_cycle(conn, circuit["id"], settings, now)
        except psycopg.OperationalError as exc:
            log.error("database unavailable, retrying next cycle: %s", exc)
        time.sleep(_seconds_until_next_cycle(settings))


def run_cycle(conn: psycopg.Connection, circuit_id: int, settings: Settings, now: datetime) -> None:
    _run_job(conn, "detect", circuit_id, lambda: pipeline.score_new_buckets(conn, circuit_id, settings, now))
    if pipeline.retrain_due(conn, circuit_id, settings, now):
        _run_job(conn, "forecast", circuit_id, lambda: pipeline.retrain(conn, circuit_id, settings, now))


def _run_job(conn: psycopg.Connection, job: str, circuit_id: int, step: Callable[[], str]) -> None:
    started = datetime.now(timezone.utc)
    try:
        detail, ok = step(), True
    except psycopg.OperationalError:
        raise  # connection lost; the main loop reconnects
    except Exception as exc:  # one failing step must not take the worker down
        log.exception("%s failed for circuit %s", job, circuit_id)
        detail, ok = f"{type(exc).__name__}: {exc}", False
    finished = datetime.now(timezone.utc)
    queries.record_job(conn, job, circuit_id, started, finished, ok, detail)
    log.info("circuit %s %s: %s", circuit_id, job, detail)


def _seconds_until_next_cycle(settings: Settings) -> float:
    now = datetime.now(timezone.utc)
    next_bucket = floor_bucket(now, settings.bucket, settings.local_timezone) + settings.bucket
    return max(1.0, (next_bucket + pipeline.SETTLE_DELAY - now).total_seconds())
