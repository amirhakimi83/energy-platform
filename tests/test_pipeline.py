"""The whole path behind the sensing layer: simulated node -> ingest API -> storage ->
forecasting and detection -> dashboard API."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from energy_platform.analytics import pipeline
from energy_platform.localtime import LocalCalendar, local_midnight
from energy_platform.simulator import DeviceLink, ExtraLoad, HouseholdCircuit, backfill
from energy_platform.storage import queries

pytestmark = [pytest.mark.db, pytest.mark.slow]


def test_heater_left_on_at_night_is_detected_and_shown(client, conn, settings):
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    night = local_midnight(end - timedelta(days=1), settings.local_timezone) + timedelta(hours=2)
    heater = ExtraLoad(pd.Timestamp(night), pd.Timestamp(night + timedelta(hours=2)), amps=3.0, kind="sustained")

    circuit = HouseholdCircuit(LocalCalendar.from_settings(settings), seed=11)
    circuit.extra = [heater]
    link = DeviceLink("http://testserver", "test-key", "sim-test", boot_id=0, client=client)
    backfill(link, circuit, end - timedelta(days=10), end, interval_s=60)
    circuit_id = link.circuit_id()

    pipeline.replay(conn, circuit_id, settings, end - timedelta(days=2), end)

    assert queries.latest_run(conn, circuit_id) is not None
    events = client.get(f"/api/circuits/{circuit_id}/anomalies?days=7").json()
    overlapping = [
        e for e in events
        if datetime.fromisoformat(e["start"]) < heater.end and datetime.fromisoformat(e["end"]) > heater.start
    ]
    assert overlapping, events
    assert overlapping[0]["kind"] == "sustained"
    # 3 A for two hours at 230 V is about 1.4 kWh; the detector should see most of it.
    assert overlapping[0]["excess_kwh"] > 0.8

    series = client.get(f"/api/circuits/{circuit_id}/series?hours=24&ahead=6").json()
    assert len(series["t"]) == 24 * 4 + 1 + 6 * 4
    assert sum(v is not None for v in series["expected"]) > 100

    summary = client.get(f"/api/circuits/{circuit_id}/summary").json()
    assert summary["model"] is not None
    # the simulated household uses 3 to 5 kWh a day
    assert 0.5 < summary["forecast_kwh"] < 4


def test_replay_works_after_the_worker_has_already_run(client, conn, settings):
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    link = DeviceLink("http://testserver", "test-key", "sim-test", boot_id=0, client=client)
    backfill(link, HouseholdCircuit(LocalCalendar.from_settings(settings)), end - timedelta(days=5), end, interval_s=60)
    circuit_id = link.circuit_id()

    # What a freshly started worker does: train now, then score whatever it can.
    pipeline.retrain(conn, circuit_id, settings, end)
    pipeline.score_new_buckets(conn, circuit_id, settings, end)

    pipeline.replay(conn, circuit_id, settings, end - timedelta(days=1), end)
    scores = queries.scores_between(conn, circuit_id, end - timedelta(days=1), end)
    assert len(scores) > 80


def test_replaying_twice_does_not_duplicate_work(client, conn, settings):
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    link = DeviceLink("http://testserver", "test-key", "sim-test", boot_id=0, client=client)
    backfill(link, HouseholdCircuit(LocalCalendar.from_settings(settings)), end - timedelta(days=5), end, interval_s=60)
    circuit_id = link.circuit_id()

    pipeline.replay(conn, circuit_id, settings, end - timedelta(days=1), end)
    runs = conn.execute("SELECT count(*) FROM forecast_runs").fetchone()[0]
    scored = conn.execute("SELECT count(*) FROM bucket_scores").fetchone()[0]
    pipeline.replay(conn, circuit_id, settings, end - timedelta(days=1), end)

    assert conn.execute("SELECT count(*) FROM forecast_runs").fetchone()[0] == runs
    assert conn.execute("SELECT count(*) FROM bucket_scores").fetchone()[0] == scored
