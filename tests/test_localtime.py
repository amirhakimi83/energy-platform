from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from energy_platform.localtime import LocalCalendar, floor_bucket, local_midnight, parse_weekdays

UTC = timezone.utc


def test_buckets_follow_the_local_clock():
    ts = datetime(2026, 11, 8, 18, 52, tzinfo=UTC)  # 22:22 in Tehran, UTC+03:30
    assert floor_bucket(ts, timedelta(minutes=15), "Asia/Tehran") == datetime(2026, 11, 8, 18, 45, tzinfo=UTC)
    # Hourly buckets start on the local hour, which is half past in UTC.
    assert floor_bucket(ts, timedelta(hours=1), "Asia/Tehran") == datetime(2026, 11, 8, 18, 30, tzinfo=UTC)


def test_local_midnight():
    ts = datetime(2026, 11, 8, 20, 40, tzinfo=UTC)  # ten past midnight on the 9th in Tehran
    assert local_midnight(ts, "Asia/Tehran") == datetime(2026, 11, 8, 20, 30, tzinfo=UTC)


def test_fridays_and_public_holidays_are_days_off():
    calendar = LocalCalendar("Asia/Tehran", parse_weekdays("fri"), "IR")
    days = pd.DatetimeIndex([
        "2026-11-09",  # Monday
        "2026-11-12",  # Thursday
        "2026-11-06",  # Friday
        "2026-03-21",  # Nowruz, a Saturday
        "2026-03-23",  # Nowruz holiday, a Monday
    ])
    assert calendar.off_day_mask(days).tolist() == [False, False, True, True, True]


def test_holidays_can_be_switched_off():
    calendar = LocalCalendar("Asia/Tehran", parse_weekdays("fri"), "")
    assert not calendar.off_day_mask(pd.DatetimeIndex(["2026-03-21"]))[0]


def test_unknown_weekday_names_are_rejected():
    with pytest.raises(ValueError, match="friday"):
        parse_weekdays("thu, friday")
