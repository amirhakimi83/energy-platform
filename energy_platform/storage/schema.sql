-- Storage layer. Every statement is idempotent, so `init-db` can be run again safely.
-- Timestamps are timestamptz and the application always talks to the server in UTC.

CREATE TABLE IF NOT EXISTS circuits (
    id              serial PRIMARY KEY,
    device_id       text NOT NULL UNIQUE,
    name            text NOT NULL,
    nominal_voltage real NOT NULL DEFAULT 230,
    created_at      timestamptz NOT NULL DEFAULT now()
);

-- One row per RMS measurement from a sensing node. (boot_id, seq) identifies a sample,
-- so a batch the device re-sends after a lost response is not stored twice, and gaps in
-- seq tell us exactly how many samples never made it to the database.
CREATE TABLE IF NOT EXISTS readings (
    circuit_id  integer NOT NULL REFERENCES circuits (id),
    boot_id     bigint NOT NULL,
    seq         bigint NOT NULL,
    ts          timestamptz NOT NULL,
    current_a   real NOT NULL,
    received_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (circuit_id, boot_id, seq)
);

CREATE INDEX IF NOT EXISTS readings_circuit_ts ON readings (circuit_id, ts);

-- A trained model and the forecast it produced. issued_at is the cut-off: the model
-- saw only data before it, and the forecast starts from it.
CREATE TABLE IF NOT EXISTS forecast_runs (
    id             serial PRIMARY KEY,
    circuit_id     integer NOT NULL REFERENCES circuits (id),
    issued_at      timestamptz NOT NULL,
    created_at     timestamptz NOT NULL DEFAULT now(),
    train_from     timestamptz NOT NULL,
    train_points   integer NOT NULL,
    bucket_minutes integer NOT NULL,
    fit_seconds    real NOT NULL
);

CREATE INDEX IF NOT EXISTS forecast_runs_circuit_issued ON forecast_runs (circuit_id, issued_at);

-- expected_a is the forecast mean current of the bucket starting at ts; scale_a is the
-- usual size of the forecast error at that time of day (see analytics/forecasting.py).
CREATE TABLE IF NOT EXISTS forecasts (
    run_id     integer NOT NULL REFERENCES forecast_runs (id) ON DELETE CASCADE,
    ts         timestamptz NOT NULL,
    expected_a real NOT NULL,
    scale_a    real NOT NULL,
    PRIMARY KEY (run_id, ts)
);

-- What the detector saw for each finished bucket. Events shown to the user are built
-- by grouping consecutive flagged buckets.
CREATE TABLE IF NOT EXISTS bucket_scores (
    circuit_id   integer NOT NULL REFERENCES circuits (id),
    bucket_start timestamptz NOT NULL,
    run_id       integer NOT NULL REFERENCES forecast_runs (id) ON DELETE CASCADE,
    actual_a     real NOT NULL,
    expected_a   real NOT NULL,
    scale_a      real NOT NULL,
    z            real NOT NULL,
    flagged      boolean NOT NULL,
    scored_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (circuit_id, bucket_start)
);

-- Ground truth for evaluating the detector: periods in which an abnormal load was
-- switched on deliberately (or injected by the simulator).
CREATE TABLE IF NOT EXISTS controlled_events (
    id         serial PRIMARY KEY,
    circuit_id integer NOT NULL REFERENCES circuits (id),
    started_at timestamptz NOT NULL,
    ended_at   timestamptz,
    note       text NOT NULL DEFAULT '',
    CHECK (ended_at IS NULL OR ended_at > started_at)
);

-- One row per worker job execution; used for health checks and the stability report.
CREATE TABLE IF NOT EXISTS job_runs (
    id          bigserial PRIMARY KEY,
    job         text NOT NULL,
    circuit_id  integer REFERENCES circuits (id),
    started_at  timestamptz NOT NULL,
    finished_at timestamptz NOT NULL,
    ok          boolean NOT NULL,
    detail      text NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS job_runs_job_finished ON job_runs (job, finished_at);
