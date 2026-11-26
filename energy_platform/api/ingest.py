"""The endpoint sensing nodes upload their measurements to.

A node sends batches of RMS current samples:

    POST /api/ingest
    X-Api-Key: <INGEST_API_KEY>
    {"device_id": "kitchen", "boot_id": 2871361, "samples": [{"seq": 41, "ts": 1731090000123, "irms": 1.284}, ...]}

`boot_id` is a random number the node picks at power-up and `seq` counts samples from
zero after that. A 200 response means the whole batch is stored (or was stored before)
and the node may drop it from its buffer; on any other outcome it keeps the batch and
tries again later.
"""

import secrets
import time

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from energy_platform.api.deps import ConnDep, SettingsDep
from energy_platform.storage import queries

router = APIRouter()

# Anything stamped before 2020 means the node never got the time from NTP.
EARLIEST_TS_MS = 1_577_836_800_000
MAX_CLOCK_AHEAD_MS = 5 * 60 * 1000


class Sample(BaseModel):
    seq: int = Field(ge=0)
    ts: int = Field(description="Unix time of the measurement, milliseconds")
    irms: float = Field(ge=0, le=500, description="RMS current, amperes")


class Batch(BaseModel):
    device_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    boot_id: int = Field(ge=0, lt=2**63)
    samples: list[Sample] = Field(min_length=1, max_length=5000)


class IngestResult(BaseModel):
    accepted: int
    duplicates: int
    rejected: int = Field(description="samples with an impossible timestamp, dropped")


@router.post("/api/ingest", response_model=IngestResult)
def ingest(batch: Batch, conn: ConnDep, settings: SettingsDep, x_api_key: str = Header(default="")) -> IngestResult:
    if not secrets.compare_digest(x_api_key.encode(), settings.ingest_api_key.encode()):
        raise HTTPException(status_code=401, detail="invalid API key")

    latest_allowed = time.time() * 1000 + MAX_CLOCK_AHEAD_MS
    valid = [s for s in batch.samples if EARLIEST_TS_MS <= s.ts <= latest_allowed]
    circuit_id = queries.register_circuit(conn, batch.device_id, settings.nominal_voltage)
    accepted = 0
    if valid:
        accepted = queries.insert_readings(
            conn, circuit_id, batch.boot_id,
            seqs=[s.seq for s in valid],
            timestamps_ms=[s.ts for s in valid],
            currents=[s.irms for s in valid],
        )
    return IngestResult(
        accepted=accepted,
        duplicates=len(valid) - accepted,
        rejected=len(batch.samples) - len(valid),
    )
