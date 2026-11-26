from datetime import date, datetime, timedelta, timezone

import pandas as pd

from energy_platform.localtime import LocalCalendar
from energy_platform.simulator import HouseholdCircuit, backfill, daily_loads, random_anomalies

UTC = timezone.utc
CALENDAR = LocalCalendar("Asia/Tehran", frozenset({4}), "IR")


def test_a_day_always_gets_the_same_schedule():
    assert daily_loads(date(2026, 11, 3), False, seed=5) == daily_loads(date(2026, 11, 3), False, seed=5)
    assert daily_loads(date(2026, 11, 3), False, seed=5) != daily_loads(date(2026, 11, 4), False, seed=5)


def test_household_current_is_plausible():
    times = pd.date_range("2026-11-01", periods=7 * 8640, freq="10s", tz="UTC")
    amps = HouseholdCircuit(CALENDAR, seed=3).current(times)
    assert amps.min() >= 0
    kwh_per_day = amps.mean() * 230 * 24 / 1000
    assert 2 < kwh_per_day < 7
    hour = CALENDAR.to_local(times).hour
    assert amps[hour == 21].mean() > 2 * amps[hour == 4].mean()


def test_injected_anomalies_are_inside_the_period_and_apart():
    start, end = datetime(2026, 10, 1, tzinfo=UTC), datetime(2026, 10, 31, tzinfo=UTC)
    anomalies = random_anomalies(start, end, 6, CALENDAR, seed=4)
    assert len(anomalies) == 6
    assert all(start <= a.start < a.end <= end for a in anomalies)
    assert {a.kind for a in anomalies} == {"spike", "sustained"}
    assert all(a.end < b.start for a, b in zip(anomalies, anomalies[1:]))


def test_backfill_numbers_samples_by_their_place_on_the_grid():
    class RecordingLink:
        def __init__(self):
            self.batches = []

        def upload(self, samples):
            self.batches.append(samples)
            return {"accepted": len(samples)}

    link = RecordingLink()
    start = datetime(2026, 11, 1, 0, 0, 5, tzinfo=UTC)  # between two grid points
    end = start + timedelta(hours=1)
    stored = backfill(link, HouseholdCircuit(CALENDAR), start, end, interval_s=10, batch_size=100)

    samples = [s for batch in link.batches for s in batch]
    assert stored == len(samples) == 360
    assert samples[0]["ts"] == int(start.timestamp() + 5) * 1000
    assert samples[-1]["ts"] < end.timestamp() * 1000
    assert all(s["ts"] == s["seq"] * 10_000 for s in samples)
