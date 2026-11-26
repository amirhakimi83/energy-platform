"""Read API for the dashboard, and the log of controlled events used in evaluation.

Series meant for charts (`live`, `series`) are column-wise with Unix-second timestamps,
which is what uPlot takes directly. Everything else uses ISO 8601.
"""

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from energy_platform.analytics import detection
from energy_platform.api.deps import ConnDep, SettingsDep
from energy_platform.config import Settings
from energy_platform.localtime import bucket_origin, floor_bucket, local_midnight
from energy_platform.storage import queries

router = APIRouter(prefix="/api")

# The summary reports forecast energy this far ahead. A run is at most RETRAIN_HOURS old
# and covers HORIZON_HOURS, so with the defaults (6 and 24) twelve hours are always covered.
SUMMARY_AHEAD = timedelta(hours=12)


@router.get("/info")
def info(settings: SettingsDep) -> dict:
    """What the dashboard needs to label things the way the backend computes them."""
    return {
        "timezone": settings.local_timezone,
        "bucket_minutes": settings.bucket_minutes,
        "band_z": settings.sustained_z,
        "spike_z": settings.spike_z,
        "min_training_days": settings.min_training_days,
    }


@router.get("/circuits")
def circuits(conn: ConnDep) -> list[dict]:
    return queries.list_circuits(conn)


@router.get("/circuits/{circuit_id}/summary")
def summary(circuit_id: int, conn: ConnDep, settings: SettingsDep) -> dict:
    circuit = _circuit_or_404(conn, circuit_id)
    volts = circuit["nominal_voltage"]
    now = _now()

    latest = queries.latest_reading(conn, circuit_id)
    midnight = local_midnight(now, settings.local_timezone)
    mean_today = queries.mean_current(conn, circuit_id, midnight, now)
    # Hours without data are assumed to look like the rest of the day.
    energy_today = None
    if mean_today is not None:
        energy_today = mean_today * volts * ((now - midnight) / timedelta(hours=1)) / 1000

    span = queries.reading_span(conn, circuit_id)
    run = queries.latest_run(conn, circuit_id)
    events, last_end = _recent_events(conn, circuit_id, settings, now - timedelta(days=1), now)
    ongoing = [event for event in events if _is_ongoing(event, last_end, now, settings)]

    # Expected energy over the coming hours, only if the forecast covers all of them.
    current = floor_bucket(now, settings.bucket, settings.local_timezone)
    upcoming = queries.forecast_for(conn, circuit_id, current, current + SUMMARY_AHEAD, settings.horizon)
    forecast_kwh = None
    if len(upcoming) == SUMMARY_AHEAD // settings.bucket:
        bucket_hours = settings.bucket / timedelta(hours=1)
        forecast_kwh = float(upcoming["expected_a"].sum()) * volts * bucket_hours / 1000

    return {
        "circuit": circuit,
        "latest": None if latest is None else {
            "ts": latest[0],
            "current_a": latest[1],
            "power_w": latest[1] * volts,
            "age_s": (now - latest[0]).total_seconds(),
        },
        "energy_today_kwh": energy_today,
        "forecast_hours": SUMMARY_AHEAD / timedelta(hours=1),
        "forecast_kwh": forecast_kwh,
        "history_days": 0.0 if span is None else (span[1] - span[0]) / timedelta(days=1),
        "model": None if run is None else {
            "issued_at": run["issued_at"],
            "train_points": run["train_points"],
            "fit_seconds": run["fit_seconds"],
        },
        "active_anomaly": _event_json(ongoing[-1], volts, ongoing=True) if ongoing else None,
    }


@router.get("/circuits/{circuit_id}/live")
def live(circuit_id: int, conn: ConnDep, minutes: int = Query(10, ge=1, le=180)) -> dict:
    """Raw samples of the last `minutes`."""
    _circuit_or_404(conn, circuit_id)
    now = _now()
    # The upper bound leaves room for a node whose clock runs a little ahead.
    frame = queries.readings_between(conn, circuit_id, now - timedelta(minutes=minutes), now + timedelta(minutes=5))
    return {
        "t": [round(ts.timestamp(), 3) for ts in frame.index],
        "current_a": [round(float(value), 3) for value in frame["current_a"]],
    }


@router.get("/circuits/{circuit_id}/series")
def series(circuit_id: int, conn: ConnDep, settings: SettingsDep,
           hours: int = Query(24, ge=1, le=24 * 14), ahead: int = Query(6, ge=0, le=48)) -> dict:
    """Mean current per bucket for the last `hours` with forecast, normal band and flags.

    The band is forecast +/- band_z times the usual error at that hour, i.e. the range
    the sustained-anomaly rule treats as normal. The forecast continues `ahead` hours
    past the current bucket.
    """
    _circuit_or_404(conn, circuit_id)
    size = settings.bucket
    now = _now()
    current = floor_bucket(now, size, settings.local_timezone)
    start = current - timedelta(hours=hours)
    end = current + size + timedelta(hours=ahead)

    origin = bucket_origin(settings.local_timezone)
    actual = queries.bucket_means(conn, circuit_id, start, current + size, size, origin)
    forecast = queries.forecast_for(conn, circuit_id, start, end, settings.horizon)
    scores = queries.scores_between(conn, circuit_id, start, end)

    frame = pd.DataFrame(index=pd.date_range(start, end, freq=size, inclusive="left"))
    frame = frame.join(actual["actual_a"]).join(forecast[["expected_a", "scale_a"]]).join(scores["flagged"])
    band = settings.sustained_z * frame["scale_a"]
    return {
        "bucket_minutes": settings.bucket_minutes,
        "band_z": settings.sustained_z,
        "now": now.timestamp(),
        "t": [int(ts.timestamp()) for ts in frame.index],
        "actual": _column(frame["actual_a"]),
        "expected": _column(frame["expected_a"]),
        "lower": _column((frame["expected_a"] - band).clip(lower=0)),
        "upper": _column(frame["expected_a"] + band),
        "flagged": frame["flagged"].eq(True).tolist(),
    }


@router.get("/circuits/{circuit_id}/anomalies")
def anomalies(circuit_id: int, conn: ConnDep, settings: SettingsDep,
              days: int = Query(7, ge=1, le=90)) -> list[dict]:
    """Detected anomaly events, newest first."""
    circuit = _circuit_or_404(conn, circuit_id)
    now = _now()
    events, last_end = _recent_events(conn, circuit_id, settings, now - timedelta(days=days), now)
    return [
        _event_json(event, circuit["nominal_voltage"], ongoing=_is_ongoing(event, last_end, now, settings))
        for event in reversed(events)
    ]


@router.get("/health")
def health(conn: ConnDep) -> dict:
    """How fresh each stage of the pipeline is, per circuit."""
    now = _now()
    circuits = []
    for circuit in queries.list_circuits(conn):
        latest = queries.latest_reading(conn, circuit["id"])
        counts = queries.sample_counts(conn, circuit["id"], now - timedelta(hours=24), now + timedelta(minutes=5))
        circuits.append({
            "id": circuit["id"],
            "name": circuit["name"],
            "last_reading_age_s": None if latest is None else (now - latest[0]).total_seconds(),
            "samples_24h": {
                "received": int(counts["received"].sum()),
                "expected": int((counts["last_seq"] - counts["first_seq"] + 1).sum()),
            },
            "jobs": {job: queries.last_job(conn, job, circuit["id"]) for job in ("detect", "forecast")},
        })
    return {"status": "ok", "time": now, "circuits": circuits}


class ControlledEventIn(BaseModel):
    """Times without a UTC offset are read as local time; a missing start means now."""

    note: str = Field(default="", max_length=500)
    started_at: datetime | None = None
    ended_at: datetime | None = None


@router.get("/circuits/{circuit_id}/controlled-events")
def list_controlled_events(circuit_id: int, conn: ConnDep, days: int = Query(30, ge=1, le=365)) -> list[dict]:
    _circuit_or_404(conn, circuit_id)
    now = _now()
    return queries.controlled_events(conn, circuit_id, now - timedelta(days=days), now + timedelta(days=1))[::-1]


@router.post("/circuits/{circuit_id}/controlled-events", status_code=201)
def add_controlled_event(circuit_id: int, body: ControlledEventIn, conn: ConnDep, settings: SettingsDep) -> dict:
    """Record a deliberately caused abnormal load. Without ended_at the event stays open
    until /api/controlled-events/{id}/stop is called."""
    _circuit_or_404(conn, circuit_id)
    tz = ZoneInfo(settings.local_timezone)
    started = _aware(body.started_at, tz) if body.started_at else None
    ended = _aware(body.ended_at, tz) if body.ended_at else None
    if ended is not None and ended <= (started or _now()):
        raise HTTPException(status_code=422, detail="ended_at must be after started_at")
    return queries.add_controlled_event(conn, circuit_id, started, ended, body.note)


@router.post("/controlled-events/{event_id}/stop")
def stop_controlled_event(event_id: int, conn: ConnDep) -> dict:
    ended = queries.end_controlled_event(conn, event_id)
    if ended is None:
        raise HTTPException(status_code=404, detail="no open event with this id")
    return {"id": event_id, "ended_at": ended}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: datetime, tz: ZoneInfo) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=tz)


def _circuit_or_404(conn, circuit_id: int) -> dict:
    circuit = queries.get_circuit(conn, circuit_id)
    if circuit is None:
        raise HTTPException(status_code=404, detail="unknown circuit")
    return circuit


def _column(values: pd.Series) -> list[float | None]:
    return [None if pd.isna(value) else round(float(value), 4) for value in values]


def _recent_events(conn, circuit_id: int, settings: Settings, start: datetime, end: datetime):
    scores = queries.scores_between(conn, circuit_id, start, end)
    events = detection.group_events(scores, settings.bucket, settings.sustained_buckets)
    last_end = scores.index[-1] + settings.bucket if len(scores) else None
    return events, last_end


def _is_ongoing(event: detection.Event, last_end, now: datetime, settings: Settings) -> bool:
    # Ongoing means the newest scored bucket is part of the event, and that bucket is
    # recent (if the node went offline mid-event we no longer know).
    return last_end is not None and event.end == last_end and now - last_end <= 2 * settings.bucket


def _event_json(event: detection.Event, volts: float, ongoing: bool) -> dict:
    return {
        "start": event.start.to_pydatetime(),
        "end": event.end.to_pydatetime(),
        "kind": event.kind,
        "peak_z": round(event.peak_z, 2),
        "excess_kwh": round(event.excess_ah * volts / 1000, 3),
        "ongoing": ongoing,
    }
