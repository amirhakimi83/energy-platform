"""Runtime settings.

Every field can be overridden by an environment variable with the same name in upper
case (DATABASE_URL, BUCKET_MINUTES, ...). A .env file in the working directory is read
first, so nothing has to be exported by hand during development.
"""

import os
from dataclasses import dataclass, fields
from datetime import timedelta
from functools import lru_cache

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    database_url: str = "postgresql://energy:energy@localhost:5432/energy"
    ingest_api_key: str = "change-me"
    local_timezone: str = "Asia/Tehran"
    # The CT clamp only measures current. Power and energy shown to the user assume
    # this voltage and a power factor of one, so they are estimates.
    nominal_voltage: float = 230.0

    # Forecasting
    bucket_minutes: int = 15
    training_days: int = 28
    min_training_days: float = 3.0
    horizon_hours: int = 24
    retrain_hours: int = 6
    off_days: str = "fri"
    holidays_country: str = "IR"

    # Anomaly rules, see analytics/detection.py
    spike_z: float = 4.0
    sustained_z: float = 2.5
    sustained_buckets: int = 3
    min_excess_a: float = 0.1

    def __post_init__(self):
        if self.bucket_minutes <= 0 or 1440 % self.bucket_minutes:
            raise ValueError("BUCKET_MINUTES must divide a day evenly (5, 10, 15, 30, 60, ...)")

    @property
    def bucket(self) -> timedelta:
        return timedelta(minutes=self.bucket_minutes)

    @property
    def horizon(self) -> timedelta:
        return timedelta(hours=self.horizon_hours)


@lru_cache
def get_settings() -> Settings:
    load_dotenv()
    values = {}
    for field in fields(Settings):
        raw = os.environ.get(field.name.upper())
        if raw is None:
            continue
        kind = type(field.default)
        try:
            values[field.name] = kind(raw.strip())
        except ValueError:
            raise SystemExit(f"{field.name.upper()}={raw!r} is not a valid {kind.__name__}") from None
    return Settings(**values)
