from datetime import datetime, timedelta, timezone

import pytest

from energy_platform.evaluation.stability import build_report, format_report
from energy_platform.storage import queries

pytestmark = pytest.mark.db

T0 = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
BUCKET = timedelta(minutes=15)


def store(conn, circuit_id, boot_id, seqs, start):
    queries.insert_readings(
        conn, circuit_id, boot_id,
        seqs=list(seqs),
        timestamps_ms=[int((start + timedelta(seconds=2 * i)).timestamp() * 1000) for i in range(len(seqs))],
        currents=[1.0] * len(seqs),
    )


def test_report_counts_lost_samples_gaps_reboots_and_job_trouble(conn):
    circuit_id = queries.register_circuit(conn, "node-1", 230)
    # First boot: seq 0..99 every two seconds, but 40..44 never arrived.
    seqs = [s for s in range(100) if not 40 <= s <= 44]
    store(conn, circuit_id, 1, seqs[:40], T0)
    store(conn, circuit_id, 1, seqs[40:], T0 + timedelta(seconds=90))
    # The node rebooted ten minutes later and counts from zero again.
    store(conn, circuit_id, 2, range(50), T0 + timedelta(minutes=13))

    for minute, ok in ((0, True), (15, True), (30, False), (60, True)):
        started = T0 + timedelta(minutes=minute)
        queries.record_job(conn, "detect", circuit_id, started, started + timedelta(seconds=1), ok, "")

    report = build_report(conn, circuit_id, T0, T0 + timedelta(hours=2), BUCKET)

    assert (report.received, report.expected, report.lost) == (145, 150, 5)
    assert report.boots == 2
    assert report.sample_interval_s == 2.0
    assert [round(seconds) for _, seconds in report.gaps] == [12, 582]

    detect = report.jobs.set_index("job").loc["detect"]
    assert (detect.runs, detect.failures) == (4, 1)
    assert detect.longest_gap_min == pytest.approx(45)

    text = format_report(report, "node-1", "Asia/Tehran")
    assert "145 received of 150 sent (lost 5" in text
