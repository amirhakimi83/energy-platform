"""Local time: bucket alignment and which days count as days off.

Timestamps are stored and compared in UTC. The household's timezone matters in two
places only: buckets are aligned to its midnight, and consumption follows its clock
and calendar (the weekend is Friday in Iran, and public holidays look like Fridays).
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import holidays
import numpy as np
import pandas as pd

WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def bucket_origin(tz_name: str) -> datetime:
    """Local midnight of 2000-01-01, expressed in UTC. Buckets are counted from here."""
    return datetime(2000, 1, 1, tzinfo=ZoneInfo(tz_name)).astimezone(timezone.utc)


def floor_bucket(ts: datetime, size: timedelta, tz_name: str) -> datetime:
    origin = bucket_origin(tz_name)
    return origin + (ts - origin) // size * size


def local_midnight(ts: datetime, tz_name: str) -> datetime:
    """Start of the local day containing `ts`, in UTC."""
    local = ts.astimezone(ZoneInfo(tz_name))
    return local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)


def parse_weekdays(text: str) -> frozenset[int]:
    names = [name.strip().lower() for name in text.split(",") if name.strip()]
    unknown = sorted(set(names) - set(WEEKDAYS))
    if unknown:
        raise ValueError(f"unknown weekday name(s): {', '.join(unknown)}")
    return frozenset(WEEKDAYS.index(name) for name in names)


@lru_cache(maxsize=16)
def _public_holidays(country: str, years: tuple[int, ...]):
    return holidays.country_holidays(country, years=years)


@dataclass(frozen=True)
class LocalCalendar:
    timezone: str
    off_weekdays: frozenset[int] = frozenset({4})
    holidays_country: str = ""

    @classmethod
    def from_settings(cls, settings) -> "LocalCalendar":
        return cls(
            timezone=settings.local_timezone,
            off_weekdays=parse_weekdays(settings.off_days),
            holidays_country=settings.holidays_country.strip().upper(),
        )

    def to_local(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """UTC timestamps -> naive local wall-clock times."""
        return index.tz_convert(self.timezone).tz_localize(None)

    def off_day_mask(self, local: pd.DatetimeIndex) -> np.ndarray:
        if len(local) == 0:
            return np.zeros(0, dtype=bool)
        off = np.isin(local.day_of_week, list(self.off_weekdays))
        if self.holidays_country:
            years = tuple(range(local.year.min(), local.year.max() + 1))
            days = _public_holidays(self.holidays_country, years)
            off |= np.array([day in days for day in local.date])
        return off
