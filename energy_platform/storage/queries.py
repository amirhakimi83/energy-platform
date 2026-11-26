"""SQL used by the API, the analytics worker and the evaluation scripts.

Every function takes an open connection; callers decide how connections are pooled and
which statements share a transaction. Time ranges are half-open: [start, end).
"""

from datetime import datetime, timedelta

import pandas as pd
from psycopg import Connection
from psycopg.rows import dict_row


def _frame(rows, columns: list[str], index: str) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=columns)
    frame[index] = pd.to_datetime(frame[index], utc=True)
    return frame.set_index(index)


# Circuits

def find_circuit_id(conn: Connection, device_id: str) -> int | None:
    row = conn.execute("SELECT id FROM circuits WHERE device_id = %s", (device_id,)).fetchone()
    return row[0] if row else None


def register_circuit(conn: Connection, device_id: str, nominal_voltage: float) -> int:
    """Circuit measured by `device_id`, created the first time the device uploads."""
    circuit_id = find_circuit_id(conn, device_id)
    if circuit_id is None:
        conn.execute(
            "INSERT INTO circuits (device_id, name, nominal_voltage) VALUES (%s, %s, %s)"
            " ON CONFLICT (device_id) DO NOTHING",
            (device_id, device_id, nominal_voltage),
        )
        circuit_id = find_circuit_id(conn, device_id)
    return circuit_id


def list_circuits(conn: Connection) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute("SELECT id, device_id, name, nominal_voltage FROM circuits ORDER BY id").fetchall()


def get_circuit(conn: Connection, circuit_id: int) -> dict | None:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            "SELECT id, device_id, name, nominal_voltage FROM circuits WHERE id = %s", (circuit_id,)
        ).fetchone()


def update_circuit(conn: Connection, circuit_id: int, name: str | None = None,
                   nominal_voltage: float | None = None) -> bool:
    cur = conn.execute(
        "UPDATE circuits SET name = coalesce(%s, name), nominal_voltage = coalesce(%s, nominal_voltage)"
        " WHERE id = %s",
        (name, nominal_voltage, circuit_id),
    )
    return cur.rowcount == 1


# Readings

def insert_readings(conn: Connection, circuit_id: int, boot_id: int, seqs: list[int],
                    timestamps_ms: list[int], currents: list[float]) -> int:
    """Store a batch of samples and return how many were new.

    Samples already stored (same boot_id and seq) are skipped, which is what makes it
    safe for the node to re-send a batch whose acknowledgement it never received.
    """
    cur = conn.execute(
        """
        INSERT INTO readings (circuit_id, boot_id, seq, ts, current_a)
        SELECT %(circuit)s, %(boot)s, s.seq, to_timestamp(s.ts_ms / 1000.0), s.amps
        FROM unnest(%(seq)s::bigint[], %(ts_ms)s::bigint[], %(amps)s::real[]) AS s (seq, ts_ms, amps)
        ON CONFLICT DO NOTHING
        """,
        {"circuit": circuit_id, "boot": boot_id, "seq": seqs, "ts_ms": timestamps_ms, "amps": currents},
    )
    return cur.rowcount


def latest_reading(conn: Connection, circuit_id: int) -> tuple[datetime, float] | None:
    return conn.execute(
        "SELECT ts, current_a FROM readings WHERE circuit_id = %s ORDER BY ts DESC LIMIT 1",
        (circuit_id,),
    ).fetchone()


def readings_between(conn: Connection, circuit_id: int, start: datetime, end: datetime) -> pd.DataFrame:
    rows = conn.execute(
        "SELECT ts, current_a FROM readings WHERE circuit_id = %s AND ts >= %s AND ts < %s ORDER BY ts",
        (circuit_id, start, end),
    ).fetchall()
    return _frame(rows, ["ts", "current_a"], index="ts")


def reading_span(conn: Connection, circuit_id: int) -> tuple[datetime, datetime] | None:
    row = conn.execute("SELECT min(ts), max(ts) FROM readings WHERE circuit_id = %s", (circuit_id,)).fetchone()
    return None if row[0] is None else row


def mean_current(conn: Connection, circuit_id: int, start: datetime, end: datetime) -> float | None:
    return conn.execute(
        "SELECT avg(current_a) FROM readings WHERE circuit_id = %s AND ts >= %s AND ts < %s",
        (circuit_id, start, end),
    ).fetchone()[0]


def bucket_means(conn: Connection, circuit_id: int, start: datetime, end: datetime,
                 size: timedelta, origin: datetime) -> pd.DataFrame:
    """Mean current and number of samples per bucket. Buckets without samples are absent."""
    rows = conn.execute(
        """
        SELECT date_bin(%(size)s, ts, %(origin)s) AS bucket_start, avg(current_a), count(*)
        FROM readings
        WHERE circuit_id = %(circuit)s AND ts >= %(start)s AND ts < %(end)s
        GROUP BY 1
        ORDER BY 1
        """,
        {"size": size, "origin": origin, "circuit": circuit_id, "start": start, "end": end},
    ).fetchall()
    return _frame(rows, ["bucket_start", "actual_a", "samples"], index="bucket_start")


def sample_counts(conn: Connection, circuit_id: int, start: datetime, end: datetime) -> pd.DataFrame:
    """Samples received per boot of the sensing node, with the range of seq they span."""
    rows = conn.execute(
        """
        SELECT boot_id, count(*), min(seq), max(seq), min(ts), max(ts)
        FROM readings
        WHERE circuit_id = %s AND ts >= %s AND ts < %s
        GROUP BY boot_id
        ORDER BY min(ts)
        """,
        (circuit_id, start, end),
    ).fetchall()
    return pd.DataFrame(rows, columns=["boot_id", "received", "first_seq", "last_seq", "first_ts", "last_ts"])


def arrival_times(conn: Connection, circuit_id: int, start: datetime, end: datetime) -> pd.DataFrame:
    rows = conn.execute(
        "SELECT ts, received_at FROM readings WHERE circuit_id = %s AND ts >= %s AND ts < %s ORDER BY ts",
        (circuit_id, start, end),
    ).fetchall()
    frame = pd.DataFrame(rows, columns=["ts", "received_at"])
    for column in frame.columns:
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame


# Forecasts

def save_forecast_run(conn: Connection, circuit_id: int, *, issued_at: datetime, train_from: datetime,
                      train_points: int, bucket_minutes: int, fit_seconds: float,
                      expected: pd.Series, scale: pd.Series) -> int:
    with conn.transaction():
        run_id = conn.execute(
            """
            INSERT INTO forecast_runs
                (circuit_id, issued_at, train_from, train_points, bucket_minutes, fit_seconds)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (circuit_id, issued_at, train_from, train_points, bucket_minutes, fit_seconds),
        ).fetchone()[0]
        rows = [
            (run_id, ts.to_pydatetime(), float(value), float(spread))
            for ts, value, spread in zip(expected.index, expected.to_numpy(), scale.to_numpy())
        ]
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO forecasts (run_id, ts, expected_a, scale_a) VALUES (%s, %s, %s, %s)", rows)
    return run_id


def latest_run(conn: Connection, circuit_id: int, issued_by: datetime | None = None) -> dict | None:
    """Newest forecast run, optionally only among those issued no later than `issued_by`."""
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """
            SELECT * FROM forecast_runs
            WHERE circuit_id = %(circuit)s AND (%(by)s::timestamptz IS NULL OR issued_at <= %(by)s)
            ORDER BY issued_at DESC, id DESC
            LIMIT 1
            """,
            {"circuit": circuit_id, "by": issued_by},
        ).fetchone()


def first_run_issued_at(conn: Connection, circuit_id: int) -> datetime | None:
    return conn.execute(
        "SELECT min(issued_at) FROM forecast_runs WHERE circuit_id = %s", (circuit_id,)
    ).fetchone()[0]


def forecast_for(conn: Connection, circuit_id: int, start: datetime, end: datetime,
                 horizon: timedelta) -> pd.DataFrame:
    """Expected current and residual scale for each forecast bucket in [start, end).

    A bucket takes its value from the newest run issued no later than the bucket itself.
    Past buckets are therefore judged against the forecast that existed at the time, not
    against a later model that has already seen them.
    """
    rows = conn.execute(
        """
        SELECT DISTINCT ON (f.ts) f.ts, f.run_id, f.expected_a, f.scale_a
        FROM forecasts f
        JOIN forecast_runs r ON r.id = f.run_id
        WHERE r.circuit_id = %(circuit)s
          AND r.issued_at > %(oldest_issue)s
          AND f.ts >= %(start)s AND f.ts < %(end)s
          AND r.issued_at <= f.ts
        ORDER BY f.ts, r.issued_at DESC, r.id DESC
        """,
        {"circuit": circuit_id, "oldest_issue": start - horizon, "start": start, "end": end},
    ).fetchall()
    return _frame(rows, ["bucket_start", "run_id", "expected_a", "scale_a"], index="bucket_start")


# Bucket scores

def save_scores(conn: Connection, circuit_id: int, frame: pd.DataFrame) -> None:
    """Insert or refresh scored buckets. A bucket that was flagged once stays flagged."""
    rows = [
        (circuit_id, ts.to_pydatetime(), int(row.run_id), float(row.actual_a), float(row.expected_a),
         float(row.scale_a), float(row.z), bool(row.flagged))
        for ts, row in zip(frame.index, frame.itertuples(index=False))
    ]
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO bucket_scores
                (circuit_id, bucket_start, run_id, actual_a, expected_a, scale_a, z, flagged)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (circuit_id, bucket_start) DO UPDATE SET
                run_id = EXCLUDED.run_id,
                actual_a = EXCLUDED.actual_a,
                expected_a = EXCLUDED.expected_a,
                scale_a = EXCLUDED.scale_a,
                z = EXCLUDED.z,
                flagged = bucket_scores.flagged OR EXCLUDED.flagged
            """,
            rows,
        )


def last_scored_bucket(conn: Connection, circuit_id: int, before: datetime) -> datetime | None:
    return conn.execute(
        "SELECT max(bucket_start) FROM bucket_scores WHERE circuit_id = %s AND bucket_start < %s",
        (circuit_id, before),
    ).fetchone()[0]


def scores_between(conn: Connection, circuit_id: int, start: datetime, end: datetime) -> pd.DataFrame:
    rows = conn.execute(
        """
        SELECT bucket_start, run_id, actual_a, expected_a, scale_a, z, flagged, scored_at
        FROM bucket_scores
        WHERE circuit_id = %s AND bucket_start >= %s AND bucket_start < %s
        ORDER BY bucket_start
        """,
        (circuit_id, start, end),
    ).fetchall()
    frame = _frame(
        rows, ["bucket_start", "run_id", "actual_a", "expected_a", "scale_a", "z", "flagged", "scored_at"],
        index="bucket_start",
    )
    frame["flagged"] = frame["flagged"].astype(bool)
    frame["scored_at"] = pd.to_datetime(frame["scored_at"], utc=True)
    return frame


def delete_analytics(conn: Connection, circuit_id: int) -> None:
    """Remove all forecasts and scores of a circuit (readings and controlled events stay)."""
    with conn.transaction():
        conn.execute("DELETE FROM bucket_scores WHERE circuit_id = %s", (circuit_id,))
        conn.execute("DELETE FROM forecast_runs WHERE circuit_id = %s", (circuit_id,))


def flagged_buckets(conn: Connection, circuit_id: int, start: datetime, end: datetime) -> pd.DatetimeIndex:
    rows = conn.execute(
        "SELECT bucket_start FROM bucket_scores"
        " WHERE circuit_id = %s AND flagged AND bucket_start >= %s AND bucket_start < %s",
        (circuit_id, start, end),
    ).fetchall()
    return pd.DatetimeIndex(pd.to_datetime([row[0] for row in rows], utc=True))


# Controlled events (ground truth for evaluation)

def add_controlled_event(conn: Connection, circuit_id: int, started_at: datetime | None = None,
                         ended_at: datetime | None = None, note: str = "") -> dict:
    """Without started_at the event starts now, by the database clock."""
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            "INSERT INTO controlled_events (circuit_id, started_at, ended_at, note)"
            " VALUES (%s, coalesce(%s, now()), %s, %s)"
            " RETURNING id, started_at, ended_at, note",
            (circuit_id, started_at, ended_at, note),
        ).fetchone()


def end_controlled_event(conn: Connection, event_id: int) -> datetime | None:
    """End an open event now. Returns the end time, or None if no such open event exists."""
    # The database clock has microsecond resolution; Python's on Windows ticks every
    # ~15 ms, so a quick start/stop could otherwise get identical timestamps.
    row = conn.execute(
        "UPDATE controlled_events SET ended_at = now()"
        " WHERE id = %s AND ended_at IS NULL AND started_at < now() RETURNING ended_at",
        (event_id,),
    ).fetchone()
    return row[0] if row else None


def controlled_events(conn: Connection, circuit_id: int, start: datetime, end: datetime) -> list[dict]:
    """Events overlapping [start, end), oldest first. Open events have ended_at = None."""
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """
            SELECT id, started_at, ended_at, note
            FROM controlled_events
            WHERE circuit_id = %s AND started_at < %s AND (ended_at IS NULL OR ended_at > %s)
            ORDER BY started_at
            """,
            (circuit_id, end, start),
        ).fetchall()


# Worker jobs

def record_job(conn: Connection, job: str, circuit_id: int | None, started_at: datetime,
               finished_at: datetime, ok: bool, detail: str = "") -> None:
    conn.execute(
        "INSERT INTO job_runs (job, circuit_id, started_at, finished_at, ok, detail)"
        " VALUES (%s, %s, %s, %s, %s, %s)",
        (job, circuit_id, started_at, finished_at, ok, detail),
    )


def last_job(conn: Connection, job: str, circuit_id: int) -> dict | None:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            "SELECT started_at, finished_at, ok, detail FROM job_runs"
            " WHERE job = %s AND circuit_id = %s ORDER BY finished_at DESC LIMIT 1",
            (job, circuit_id),
        ).fetchone()


def job_runs_between(conn: Connection, circuit_id: int, start: datetime, end: datetime) -> pd.DataFrame:
    rows = conn.execute(
        """
        SELECT job, started_at, finished_at, ok, detail
        FROM job_runs
        WHERE circuit_id = %s AND started_at >= %s AND started_at < %s
        ORDER BY started_at
        """,
        (circuit_id, start, end),
    ).fetchall()
    frame = pd.DataFrame(rows, columns=["job", "started_at", "finished_at", "ok", "detail"])
    for column in ("started_at", "finished_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame
