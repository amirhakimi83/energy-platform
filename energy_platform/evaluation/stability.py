"""Integration and stability check (proposal section 4-3).

Meant to be run over a live period of several days. It answers four questions: did
every sample the node measured reach the database, how long did that take, did the
node go quiet or reboot, and did the analytics jobs keep to their schedule?
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from energy_platform.storage import queries

# A pause longer than this many sample intervals is reported as a gap.
GAP_FACTOR = 3


@dataclass
class StabilityReport:
    start: datetime
    end: datetime
    received: int
    expected: int
    boots: int
    sample_interval_s: float
    gaps: list[tuple[pd.Timestamp, float]]  # (last sample before the gap, length in seconds)
    ingest_latency_s: dict[str, float]  # measurement -> stored
    scoring_delay_s: dict[str, float]  # end of bucket -> first scored
    jobs: pd.DataFrame

    @property
    def lost(self) -> int:
        return self.expected - self.received


def build_report(conn, circuit_id: int, start: datetime, end: datetime, bucket: timedelta) -> StabilityReport:
    counts = queries.sample_counts(conn, circuit_id, start, end)
    arrivals = queries.arrival_times(conn, circuit_id, start, end)

    steps = arrivals["ts"].diff().dt.total_seconds()
    interval = float(steps.median()) if len(arrivals) > 1 else float("nan")
    gaps = [
        (arrivals["ts"].iloc[i - 1], float(steps.iloc[i]))
        for i in np.flatnonzero((steps > GAP_FACTOR * interval).to_numpy())
    ]

    scores = queries.scores_between(conn, circuit_id, start, end)
    delay = (scores["scored_at"] - scores.index.to_series(index=scores.index) - bucket).dt.total_seconds()

    return StabilityReport(
        start=start,
        end=end,
        received=int(counts["received"].sum()),
        expected=int((counts["last_seq"] - counts["first_seq"] + 1).sum()),
        boots=len(counts),
        sample_interval_s=interval,
        gaps=gaps,
        ingest_latency_s=_percentiles((arrivals["received_at"] - arrivals["ts"]).dt.total_seconds()),
        scoring_delay_s=_percentiles(delay),
        jobs=_job_summary(queries.job_runs_between(conn, circuit_id, start, end)),
    )


def _percentiles(values: pd.Series) -> dict[str, float]:
    if values.empty:
        return {}
    return {
        "p50": float(values.quantile(0.50)),
        "p95": float(values.quantile(0.95)),
        "p99": float(values.quantile(0.99)),
        "max": float(values.max()),
    }


def _job_summary(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for job, part in runs.groupby("job"):
        succeeded = part[part["ok"]]
        between = succeeded["finished_at"].diff().dt.total_seconds() / 60
        duration = (part["finished_at"] - part["started_at"]).dt.total_seconds()
        rows.append({
            "job": job,
            "runs": len(part),
            "failures": int((~part["ok"]).sum()),
            "longest_gap_min": float(between.max()) if len(succeeded) > 1 else float("nan"),
            "mean_duration_s": float(duration.mean()),
            "max_duration_s": float(duration.max()),
        })
    return pd.DataFrame(rows, columns=["job", "runs", "failures", "longest_gap_min",
                                       "mean_duration_s", "max_duration_s"])


def format_report(report: StabilityReport, circuit_name: str, tz_name: str) -> str:
    tz = ZoneInfo(tz_name)

    def local(ts) -> str:
        return pd.Timestamp(ts).tz_convert(tz).strftime("%Y-%m-%d %H:%M:%S")

    def spread(values: dict[str, float], unit: str = "s") -> str:
        if not values:
            return "no data"
        return ", ".join(f"{name} {value:.1f} {unit}" for name, value in values.items())

    hours = (report.end - report.start) / timedelta(hours=1)
    loss = report.lost / report.expected * 100 if report.expected else 0.0
    lines = [
        f"Stability report: {circuit_name}",
        f"  period          {local(report.start)} -> {local(report.end)} ({hours:.1f} h, {tz_name})",
        f"  samples         {report.received:,} received of {report.expected:,} sent "
        f"(lost {report.lost:,}, {loss:.3f}%)",
        f"  sensing node    {report.boots} boot(s) in the period, median interval {report.sample_interval_s:.1f} s",
        f"  ingest latency  {spread(report.ingest_latency_s)}",
        f"  scoring delay   {spread(report.scoring_delay_s)}  (end of bucket -> scored)",
    ]
    if report.gaps:
        lines.append(f"  gaps            {len(report.gaps)} longer than {GAP_FACTOR} sample intervals:")
        for last_seen, seconds in report.gaps[:20]:
            lines.append(f"                    after {local(last_seen)}: {seconds / 60:.1f} min")
        if len(report.gaps) > 20:
            lines.append(f"                    ... and {len(report.gaps) - 20} more")
    else:
        lines.append("  gaps            none")
    lines.append("  analytics jobs")
    if report.jobs.empty:
        lines.append("                  no job runs in the period")
    for job in report.jobs.itertuples(index=False):
        longest_gap = "n/a" if np.isnan(job.longest_gap_min) else f"{job.longest_gap_min:.1f} min"
        lines.append(
            f"    {job.job:<9} {job.runs:>5} runs, {job.failures} failed, longest gap between successes "
            f"{longest_gap}, mean {job.mean_duration_s:.2f} s, max {job.max_duration_s:.2f} s"
        )
    return "\n".join(lines)
