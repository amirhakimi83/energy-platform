"""A software stand-in for the ESP32 sensing node.

`HouseholdCircuit` produces the RMS current of one household circuit: standby load, a
fridge compressor that cycles all day, lights, TV, an electric kettle, a rice cooker and
on some days off a washing machine, plus sensor noise. Days off (Friday and public
holidays by default) follow a different routine. Each day's schedule comes from a
generator seeded with the date, so `backfill` and `live` agree on what a day looks like.

`DeviceLink` uploads samples with the same JSON protocol and (boot_id, seq) numbering
as the firmware, so everything after the sensing layer runs exactly as with hardware.
"""

import logging
import math
import secrets
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import httpx
import numpy as np
import pandas as pd

from energy_platform.localtime import LocalCalendar

log = logging.getLogger(__name__)

STANDBY_A = 0.14  # router, chargers, TV on standby: about 30 W
NOISE_A = 0.02  # sensor and ADC noise, one standard deviation
DAY = 86_400


@dataclass(frozen=True)
class Load:
    """An appliance drawing `amps` between `start` and `end`, in seconds after local midnight."""
    start: float
    end: float
    amps: float


def _around(hour: float, spread_minutes: float, rng: np.random.Generator) -> float:
    return hour * 3600 + rng.normal(0, spread_minutes * 60)


def daily_loads(day: date, off_day: bool, seed: int) -> list[Load]:
    rng = np.random.default_rng([seed, day.toordinal()])
    loads = []

    # Fridge compressor, all day; shorter pauses while people open the door.
    t = rng.uniform(0, 1800)
    while t < DAY:
        running = rng.normal(14, 2) * 60
        loads.append(Load(t, t + running, rng.normal(0.62, 0.03)))
        people_around = 7 * 3600 < t < 23 * 3600
        t += running + rng.normal(22 if people_around else 28, 4) * 60

    # Lights in the evening, and early in the morning on work days.
    loads.append(Load(_around(18, 25, rng), _around(23.5, 35, rng), 0.55))
    if not off_day and rng.random() < 0.6:
        loads.append(Load(_around(6.5, 15, rng), _around(7.5, 10, rng), 0.3))

    # TV in the evening, and late in the morning on days off.
    if rng.random() < 0.85:
        loads.append(Load(_around(19.5, 40, rng), _around(23, 40, rng), 0.45))
    if off_day and rng.random() < 0.5:
        loads.append(Load(_around(10, 30, rng), _around(13, 30, rng), 0.45))

    # Electric kettle, about 1.8 kW for a few minutes.
    for hour, chance in ((9 if off_day else 7, 0.85), (17, 0.6), (21.5, 0.5)):
        if rng.random() < chance:
            start = _around(hour, 20, rng)
            loads.append(Load(start, start + rng.uniform(3, 5) * 60, 7.8))

    # Rice cooker: cooking at about 530 W, then an hour of keep-warm.
    if rng.random() < 0.5:
        start = _around(12.5 if off_day else 19.5, 20, rng)
        cooked = start + rng.uniform(30, 40) * 60
        loads.append(Load(start, cooked, 2.3))
        loads.append(Load(cooked, cooked + 3600, 0.25))

    # Washing machine on some days off: heating the water first, then the motor.
    if off_day and rng.random() < 0.6:
        start = _around(10, 60, rng)
        loads.append(Load(start, start + 15 * 60, 8.5))
        loads.append(Load(start + 15 * 60, start + 75 * 60, 0.9))

    return loads


@dataclass(frozen=True)
class ExtraLoad:
    """An abnormal load added on top of the household, in UTC."""
    start: pd.Timestamp
    end: pd.Timestamp
    amps: float
    kind: str = "manual"

    @property
    def note(self) -> str:
        minutes = (self.end - self.start) / pd.Timedelta(minutes=1)
        return f"simulated {self.kind}: +{self.amps:.1f} A for {minutes:.0f} min"


class HouseholdCircuit:
    def __init__(self, calendar: LocalCalendar, seed: int = 1, noise_a: float = NOISE_A):
        self.calendar = calendar
        self.seed = seed
        self.noise_a = noise_a
        self.extra: list[ExtraLoad] = []
        self._noise = np.random.default_rng(seed)
        self._plans: dict[date, list[Load]] = {}

    def current(self, times: pd.DatetimeIndex) -> np.ndarray:
        """RMS current in amperes at the given UTC times."""
        local = self.calendar.to_local(times)
        midnight = local.normalize()
        seconds = (local - midnight).total_seconds().to_numpy()
        off_day = self.calendar.off_day_mask(local)

        amps = np.full(len(times), STANDBY_A)
        for day in midnight.unique():
            in_day = np.asarray(midnight == day)
            s = seconds[in_day]
            total = np.zeros(len(s))
            for load in self._plan(day.date(), bool(off_day[in_day][0])):
                total += load.amps * ((s >= load.start) & (s < load.end))
            amps[in_day] += total

        for extra in self.extra:
            amps += extra.amps * np.asarray((times >= extra.start) & (times < extra.end))
        amps += self._noise.normal(0, self.noise_a, len(times))
        return np.clip(amps, 0, None)

    def _plan(self, day: date, off_day: bool) -> list[Load]:
        if day not in self._plans:
            self._plans[day] = daily_loads(day, off_day, self.seed)
        return self._plans[day]


def random_anomalies(start: datetime, end: datetime, count: int, calendar: LocalCalendar,
                     seed: int = 1) -> list[ExtraLoad]:
    """Abnormal loads on `count` days spread evenly over [start, end).

    They alternate between the two cases the detector is meant to catch: a large load for
    10-25 minutes at an ordinary hour, and a smaller one left running for one to three
    hours when nobody uses the circuit (at night, or mid-morning on a work day).
    """
    rng = np.random.default_rng(seed)
    tz = calendar.timezone
    first_day = pd.Timestamp(start).tz_convert(tz).normalize() + pd.Timedelta(days=1)
    last_day = pd.Timestamp(end).tz_convert(tz).normalize() - pd.Timedelta(days=1)
    days = pd.date_range(first_day, last_day, freq="D")
    if count > len(days):
        raise ValueError(f"at most {len(days)} anomalies fit between {start:%Y-%m-%d} and {end:%Y-%m-%d}")

    anomalies = []
    for i, day in enumerate(days[np.linspace(0, len(days) - 1, count).round().astype(int)]):
        if i % 2 == 0:
            off_day = bool(calendar.off_day_mask(pd.DatetimeIndex([day.tz_localize(None)]))[0])
            hour = rng.uniform(0.5, 3.5) if off_day or rng.random() < 0.5 else rng.uniform(9.5, 11.5)
            minutes, amps, kind = rng.uniform(60, 180), rng.uniform(0.6, 2.0), "sustained"
        else:
            hour, minutes, amps, kind = rng.uniform(8, 22), rng.uniform(10, 25), rng.uniform(4, 8), "spike"
        begin = day + pd.Timedelta(hours=hour)
        anomalies.append(ExtraLoad(
            start=begin.tz_convert("UTC").round("s"),
            end=(begin + pd.Timedelta(minutes=minutes)).tz_convert("UTC").round("s"),
            amps=round(float(amps), 2),
            kind=kind,
        ))
    return anomalies


class DeviceLink:
    """Talks to the ingest API the way the firmware does."""

    def __init__(self, base_url: str, api_key: str, device_id: str, boot_id: int | None = None,
                 client: httpx.Client | None = None):
        # trust_env=False: the server is on the local network, so a system-wide proxy
        # (common on Windows) must not get in the way.
        self.http = client or httpx.Client(base_url=base_url, timeout=10, trust_env=False)
        self.api_key = api_key
        self.device_id = device_id
        self.boot_id = secrets.randbits(32) if boot_id is None else boot_id

    def upload(self, samples: list[dict]) -> dict:
        response = self.http.post(
            "/api/ingest",
            json={"device_id": self.device_id, "boot_id": self.boot_id, "samples": samples},
            headers={"X-Api-Key": self.api_key},
        )
        response.raise_for_status()
        return response.json()

    def circuit_id(self) -> int:
        response = self.http.get("/api/circuits")
        response.raise_for_status()
        for circuit in response.json():
            if circuit["device_id"] == self.device_id:
                return circuit["id"]
        raise LookupError(f"no circuit registered for device {self.device_id!r}")

    def record_controlled_event(self, circuit_id: int, event: ExtraLoad) -> None:
        response = self.http.post(
            f"/api/circuits/{circuit_id}/controlled-events",
            json={"started_at": event.start.isoformat(), "ended_at": event.end.isoformat(), "note": event.note},
        )
        response.raise_for_status()


def backfill(link: DeviceLink, circuit: HouseholdCircuit, start: datetime, end: datetime,
             interval_s: int = 10, batch_size: int = 2000) -> int:
    """Upload samples for [start, end) on a fixed grid of `interval_s` seconds.

    Sequence numbers are the position on that grid, so backfilling an overlapping period
    again doesn't create duplicates. Returns the number of new samples stored.
    """
    first = math.ceil(start.timestamp() / interval_s)
    last = math.ceil(end.timestamp() / interval_s)  # exclusive
    stored = 0
    for chunk in range(first, last, batch_size):
        k = np.arange(chunk, min(chunk + batch_size, last))
        amps = circuit.current(pd.to_datetime(k * interval_s, unit="s", utc=True))
        samples = [
            {"seq": int(i), "ts": int(i) * interval_s * 1000, "irms": round(float(a), 3)}
            for i, a in zip(k, amps)
        ]
        stored += link.upload(samples)["accepted"]
        if (chunk - first) // batch_size % 25 == 0 or k[-1] == last - 1:
            log.info("backfill: %3.0f%% done", (k[-1] - first + 1) / (last - first) * 100)
    return stored


def run_live(link: DeviceLink, circuit: HouseholdCircuit, interval_s: float = 2.0,
             upload_every_s: float = 10.0, max_buffer: int = 1800) -> None:
    """Measure every `interval_s` seconds and upload every `upload_every_s`, like the node.

    Samples that fail to upload stay buffered and go out with the next batch; when the
    buffer is full the oldest are dropped, again as the firmware does. Extra loads on the
    circuit are recorded as controlled events once the first upload has registered it.
    """
    seq = 0
    buffer: list[dict] = []
    unrecorded = list(circuit.extra)
    next_sample = last_upload = time.monotonic()
    log.info("simulating device %r (boot_id %d), one sample every %.1f s", link.device_id, link.boot_id, interval_s)
    while True:
        now = datetime.now(timezone.utc)
        amps = float(circuit.current(pd.DatetimeIndex([now]))[0])
        buffer.append({"seq": seq, "ts": int(now.timestamp() * 1000), "irms": round(amps, 3)})
        seq += 1
        del buffer[:-max_buffer]

        if time.monotonic() - last_upload >= upload_every_s:
            last_upload = time.monotonic()
            try:
                link.upload(buffer)
                buffer.clear()
                if unrecorded:
                    circuit_id = link.circuit_id()
                    for extra in unrecorded:
                        link.record_controlled_event(circuit_id, extra)
                    unrecorded.clear()
            except httpx.HTTPError as exc:
                log.warning("upload failed (%s); %d samples buffered", exc, len(buffer))

        # After a slow upload, skip the missed slots rather than sampling in a burst.
        next_sample = max(next_sample + interval_s, time.monotonic())
        time.sleep(max(0.0, next_sample - time.monotonic()))


def schedule_extra_load(circuit: HouseholdCircuit, after: timedelta, duration: timedelta, amps: float) -> ExtraLoad:
    begin = pd.Timestamp.now(tz="UTC").round("s") + after
    extra = ExtraLoad(begin, begin + duration, amps)
    circuit.extra.append(extra)
    return extra
