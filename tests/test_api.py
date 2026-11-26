import time
from datetime import datetime, timezone

import pandas as pd
import pytest

from energy_platform.localtime import floor_bucket
from energy_platform.storage import queries

pytestmark = pytest.mark.db

KEY = {"X-Api-Key": "test-key"}


def now_ms(offset_s: float = 0) -> int:
    return int((time.time() + offset_s) * 1000)


def upload(client, samples, device="node-1", boot_id=7):
    return client.post("/api/ingest", json={"device_id": device, "boot_id": boot_id, "samples": samples}, headers=KEY)


def recent_samples(count: int) -> list[dict]:
    return [{"seq": i, "ts": now_ms(-2 * (count - i)), "irms": round(0.5 + i / 10, 2)} for i in range(count)]


def test_ingest_needs_the_api_key(client):
    response = client.post(
        "/api/ingest",
        json={"device_id": "node-1", "boot_id": 1, "samples": recent_samples(1)},
        headers={"X-Api-Key": "wrong"},
    )
    assert response.status_code == 401


def test_a_resent_batch_is_stored_once(client):
    samples = recent_samples(10)
    assert upload(client, samples).json() == {"accepted": 10, "duplicates": 0, "rejected": 0}
    assert upload(client, samples).json() == {"accepted": 0, "duplicates": 10, "rejected": 0}
    assert [c["device_id"] for c in client.get("/api/circuits").json()] == ["node-1"]


def test_samples_with_impossible_timestamps_are_dropped(client):
    samples = [
        {"seq": 0, "ts": 1_000, "irms": 1.0},  # 1970: the node had no NTP time yet
        {"seq": 1, "ts": now_ms(3600), "irms": 1.0},  # an hour in the future
        {"seq": 2, "ts": now_ms(), "irms": 1.0},
    ]
    assert upload(client, samples).json() == {"accepted": 1, "duplicates": 0, "rejected": 2}


def test_invalid_payloads_are_refused(client):
    assert upload(client, [{"seq": 0, "ts": now_ms(), "irms": -1}]).status_code == 422
    assert upload(client, []).status_code == 422
    assert upload(client, recent_samples(1), device="bad id!").status_code == 422


def test_summary_and_live_view_before_any_model_exists(client):
    upload(client, recent_samples(10))
    circuit_id = client.get("/api/circuits").json()[0]["id"]

    summary = client.get(f"/api/circuits/{circuit_id}/summary").json()
    assert summary["latest"]["current_a"] == pytest.approx(1.4)
    assert summary["latest"]["power_w"] == pytest.approx(1.4 * 230)
    assert summary["model"] is None
    assert summary["forecast_kwh"] is None
    assert summary["active_anomaly"] is None

    live = client.get(f"/api/circuits/{circuit_id}/live?minutes=5").json()
    assert len(live["t"]) == len(live["current_a"]) == 10

    series = client.get(f"/api/circuits/{circuit_id}/series?hours=2&ahead=1").json()
    assert len(series["t"]) == 2 * 4 + 1 + 4
    assert any(v is not None for v in series["actual"])
    assert all(v is None for v in series["expected"])


def test_unknown_circuit(client):
    assert client.get("/api/circuits/999/summary").status_code == 404


def test_controlled_event_can_be_started_and_stopped_once(client):
    upload(client, recent_samples(1))
    circuit_id = client.get("/api/circuits").json()[0]["id"]

    created = client.post(f"/api/circuits/{circuit_id}/controlled-events", json={"note": "heater 1500 W"})
    assert created.status_code == 201
    event_id = created.json()["id"]

    assert client.post(f"/api/controlled-events/{event_id}/stop").status_code == 200
    assert client.post(f"/api/controlled-events/{event_id}/stop").status_code == 404

    [event] = client.get(f"/api/circuits/{circuit_id}/controlled-events").json()
    assert event["note"] == "heater 1500 W"
    assert event["ended_at"] is not None


def test_controlled_event_must_end_after_it_starts(client):
    upload(client, recent_samples(1))
    circuit_id = client.get("/api/circuits").json()[0]["id"]
    response = client.post(
        f"/api/circuits/{circuit_id}/controlled-events",
        json={"started_at": "2026-11-01T02:00:00", "ended_at": "2026-11-01T01:00:00"},
    )
    assert response.status_code == 422


def test_an_anomaly_in_the_latest_bucket_is_reported_as_ongoing(client, conn, settings):
    upload(client, recent_samples(3))
    circuit_id = client.get("/api/circuits").json()[0]["id"]

    size = settings.bucket
    current = floor_bucket(datetime.now(timezone.utc), size, settings.local_timezone)
    finished = pd.date_range(current - 4 * size, current, freq=size, inclusive="left")
    run_id = queries.save_forecast_run(
        conn, circuit_id, issued_at=finished[0].to_pydatetime(), train_from=finished[0].to_pydatetime(),
        train_points=1, bucket_minutes=settings.bucket_minutes, fit_seconds=0.1,
        expected=pd.Series(1.0, index=finished), scale=pd.Series(0.2, index=finished),
    )
    queries.save_scores(conn, circuit_id, pd.DataFrame({
        "run_id": run_id,
        "actual_a": [1.0, 1.0, 2.0, 2.0],
        "expected_a": 1.0,
        "scale_a": 0.2,
        "z": [0.0, 0.0, 5.0, 5.0],
        "flagged": [False, False, True, True],
    }, index=finished))

    summary = client.get(f"/api/circuits/{circuit_id}/summary").json()
    assert summary["active_anomaly"]["kind"] == "spike"
    [event] = client.get(f"/api/circuits/{circuit_id}/anomalies").json()
    assert event["ongoing"] is True
    # two quarter-hours at 1 A above the forecast, at 230 V
    assert event["excess_kwh"] == pytest.approx(2 * 0.25 * 230 / 1000, abs=0.001)


def test_health_reports_samples_and_jobs(client):
    upload(client, recent_samples(5))
    [circuit] = client.get("/api/health").json()["circuits"]
    assert circuit["samples_24h"] == {"received": 5, "expected": 5}
    assert circuit["jobs"] == {"detect": None, "forecast": None}
