"""Command line entry point: python -m energy_platform <command> ..."""

import argparse
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from energy_platform.config import Settings, get_settings
from energy_platform.localtime import LocalCalendar, bucket_origin
from energy_platform.storage import db, queries

log = logging.getLogger("energy_platform")


class UsageError(Exception):
    """A problem with the command or the data that the user can fix; shown without a traceback."""


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request otherwise
    try:
        args.handler(args, get_settings())
    except KeyboardInterrupt:
        pass
    except UsageError as exc:
        sys.exit(f"error: {exc}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m energy_platform",
                                     description="Electricity monitoring, forecasting and anomaly detection.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    cmd = commands.add_parser("init-db", help="create the database tables")
    cmd.set_defaults(handler=init_db)

    cmd = commands.add_parser("serve", help="run the API and the dashboard")
    cmd.add_argument("--host", default="0.0.0.0")
    cmd.add_argument("--port", type=int, default=8000)
    cmd.set_defaults(handler=serve)

    cmd = commands.add_parser("worker", help="run the analytics worker (forecasting + detection)")
    cmd.set_defaults(handler=worker)

    cmd = commands.add_parser("circuits", help="list circuits, or rename one / set its voltage")
    cmd.add_argument("id", type=int, nargs="?")
    cmd.add_argument("--name")
    cmd.add_argument("--voltage", type=float)
    cmd.set_defaults(handler=circuits)

    cmd = commands.add_parser("replay", help="run the analytics over past data, as the worker would have")
    _circuit_option(cmd)
    cmd.add_argument("--days", type=float, default=7, help="how far back to start (default 7)")
    cmd.add_argument("--reset", action="store_true", help="delete the circuit's forecasts and scores first")
    cmd.set_defaults(handler=replay)

    cmd = commands.add_parser("event", help="record a controlled event (ground truth for evaluation)")
    _circuit_option(cmd)
    cmd.add_argument("--start", required=True, help="local time, e.g. '2026-11-20 02:00'")
    cmd.add_argument("--end", required=True)
    cmd.add_argument("--note", default="")
    cmd.set_defaults(handler=add_event)

    simulate = commands.add_parser("simulate", help="stand in for the ESP32 node").add_subparsers(
        dest="mode", required=True, metavar="<mode>")
    cmd = simulate.add_parser("backfill", help="upload the last N days of simulated data")
    _device_options(cmd)
    cmd.add_argument("--days", type=float, default=35)
    cmd.add_argument("--interval", type=int, default=10, help="seconds between samples (default 10)")
    cmd.add_argument("--anomalies", type=int, default=0,
                     help="inject this many abnormal loads and record them as controlled events")
    cmd.set_defaults(handler=simulate_backfill)

    cmd = simulate.add_parser("live", help="send samples in real time, like the device")
    _device_options(cmd)
    cmd.add_argument("--interval", type=float, default=2.0, help="seconds between samples (default 2)")
    cmd.add_argument("--extra-amps", type=float, help="add an abnormal load of this many amperes ...")
    cmd.add_argument("--extra-after", type=float, default=1, help="... starting this many minutes from now ...")
    cmd.add_argument("--extra-minutes", type=float, default=30, help="... for this many minutes")
    cmd.set_defaults(handler=simulate_live)

    evaluate = commands.add_parser("evaluate", help="evaluation from section 4 of the proposal").add_subparsers(
        dest="what", required=True, metavar="<what>")
    cmd = evaluate.add_parser("forecast", help="forecast accuracy: rolling backtest, MAE/RMSE/MAPE")
    _circuit_option(cmd)
    cmd.add_argument("--folds", type=int, default=7)
    cmd.add_argument("--out", type=Path, default=Path("reports"))
    cmd.set_defaults(handler=evaluate_forecast)

    cmd = evaluate.add_parser("anomalies", help="precision/recall against controlled events")
    _circuit_option(cmd)
    cmd.add_argument("--days", type=float, default=14)
    cmd.add_argument("--out", type=Path, default=Path("reports"))
    cmd.set_defaults(handler=evaluate_anomalies)

    cmd = evaluate.add_parser("stability", help="sample loss, latency, gaps and job schedule")
    _circuit_option(cmd)
    cmd.add_argument("--hours", type=float, default=72, help="last N hours (default 72)")
    cmd.add_argument("--since", help="local time; overrides --hours")
    cmd.add_argument("--until", help="local time; default now")
    cmd.set_defaults(handler=evaluate_stability)

    return parser


def _circuit_option(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument("--circuit", type=int, help="circuit id (optional when there is only one)")


def _device_options(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument("--url", default="http://localhost:8000", help="API base URL")
    cmd.add_argument("--device", default="sim-1", help="device id to report as")
    cmd.add_argument("--seed", type=int, default=1, help="seed of the household model")


# Commands

def init_db(args, settings: Settings) -> None:
    with db.connect(settings.database_url) as conn:
        db.init_schema(conn)
    log.info("schema is up to date")


def serve(args, settings: Settings) -> None:
    import uvicorn

    from energy_platform.api.app import create_app

    uvicorn.run(create_app(settings), host=args.host, port=args.port)


def worker(args, settings: Settings) -> None:
    from energy_platform.analytics import worker as analytics_worker

    analytics_worker.run_forever(settings)


def circuits(args, settings: Settings) -> None:
    with db.connect(settings.database_url) as conn:
        if args.id is not None and not queries.update_circuit(conn, args.id, args.name, args.voltage):
            raise UsageError(f"no circuit with id {args.id}")
        for circuit in queries.list_circuits(conn):
            print(f"{circuit['id']:>3}  {circuit['name']:<24} device={circuit['device_id']:<20} "
                  f"{circuit['nominal_voltage']:g} V")


def replay(args, settings: Settings) -> None:
    from energy_platform.analytics import pipeline

    end = datetime.now(timezone.utc)
    with db.connect(settings.database_url) as conn:
        circuit_id = _resolve_circuit(conn, args.circuit)
        if args.reset:
            queries.delete_analytics(conn, circuit_id)
        pipeline.replay(conn, circuit_id, settings, end - timedelta(days=args.days), end)


def add_event(args, settings: Settings) -> None:
    start, end = _local_time(args.start, settings), _local_time(args.end, settings)
    if end <= start:
        raise UsageError("--end must be after --start")
    with db.connect(settings.database_url) as conn:
        event = queries.add_controlled_event(conn, _resolve_circuit(conn, args.circuit), start, end, args.note)
    log.info("controlled event %d recorded", event["id"])


def simulate_backfill(args, settings: Settings) -> None:
    from energy_platform import simulator

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.days)
    calendar = LocalCalendar.from_settings(settings)
    circuit = simulator.HouseholdCircuit(calendar, seed=args.seed)
    # Backfilled samples get a fixed boot id, so their seq numbers line up across runs.
    link = simulator.DeviceLink(args.url, settings.ingest_api_key, args.device, boot_id=0)
    if args.anomalies:
        try:
            circuit.extra = simulator.random_anomalies(start, end, args.anomalies, calendar, seed=args.seed)
        except ValueError as exc:
            raise UsageError(str(exc)) from None

    try:
        stored = simulator.backfill(link, circuit, start, end, interval_s=args.interval)
    except simulator.httpx.TransportError as exc:
        raise UsageError(f"can't reach the API at {args.url} ({exc}); is `serve` running?") from None
    log.info("%d new samples stored for device %r", stored, args.device)

    if circuit.extra:
        circuit_id = link.circuit_id()
        for anomaly in circuit.extra:
            link.record_controlled_event(circuit_id, anomaly)
            log.info("controlled event: %s at %s", anomaly.note, _fmt_local(anomaly.start, settings))


def simulate_live(args, settings: Settings) -> None:
    from energy_platform import simulator

    circuit = simulator.HouseholdCircuit(LocalCalendar.from_settings(settings), seed=args.seed)
    link = simulator.DeviceLink(args.url, settings.ingest_api_key, args.device)
    if args.extra_amps:
        extra = simulator.schedule_extra_load(
            circuit, timedelta(minutes=args.extra_after), timedelta(minutes=args.extra_minutes), args.extra_amps
        )
        log.info("abnormal load scheduled: %s from %s", extra.note, _fmt_local(extra.start, settings))
    simulator.run_live(link, circuit, interval_s=args.interval)


def evaluate_forecast(args, settings: Settings) -> None:
    from energy_platform.analytics.pipeline import MIN_SAMPLES
    from energy_platform.evaluation import forecast_eval

    with db.connect(settings.database_url) as conn:
        circuit_id = _resolve_circuit(conn, args.circuit)
        span = queries.reading_span(conn, circuit_id)
        if span is None:
            raise UsageError("this circuit has no readings yet")
        means = queries.bucket_means(conn, circuit_id, span[0], span[1] + settings.bucket, settings.bucket,
                                     bucket_origin(settings.local_timezone))

    history = means.loc[means["samples"] >= MIN_SAMPLES, "actual_a"]
    calendar = LocalCalendar.from_settings(settings)
    try:
        result = forecast_eval.backtest(
            history, calendar, settings.bucket, folds=args.folds, horizon=settings.horizon,
            training_days=settings.training_days, min_training_days=settings.min_training_days,
        )
    except ValueError as exc:
        raise UsageError(str(exc)) from None

    print(f"\nRolling backtest: {args.folds} folds of {settings.horizon_hours} h, "
          f"{settings.bucket_minutes}-minute buckets, training on up to {settings.training_days} days\n")
    print(_table(result.overall.drop(columns="fold")))
    print("\nPer fold:\n")
    print(_table(result.by_fold))

    args.out.mkdir(parents=True, exist_ok=True)
    result.by_fold.to_csv(args.out / "forecast_by_fold.csv", index=False)
    result.overall.to_csv(args.out / "forecast_overall.csv", index=False)
    result.predictions.to_csv(args.out / "forecast_predictions.csv")
    forecast_eval.plot(result, calendar, args.out / "forecast_backtest.png")
    print(f"\nTables and a plot of the last folds are in {args.out.resolve()}")


def evaluate_anomalies(args, settings: Settings) -> None:
    from energy_platform.analytics.detection import Rules
    from energy_platform.evaluation import anomaly_eval

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.days)
    with db.connect(settings.database_url) as conn:
        circuit_id = _resolve_circuit(conn, args.circuit)
        scores = queries.scores_between(conn, circuit_id, start, end)
        events = queries.controlled_events(conn, circuit_id, start, end)
    if scores.empty:
        raise UsageError("no scored buckets in this period; run the worker, or `replay`, first")

    scored_from, scored_to = scores.index[0], scores.index[-1] + settings.bucket
    truth = [
        (e["started_at"], e["ended_at"]) for e in events
        if e["ended_at"] is not None and e["started_at"] >= scored_from and e["ended_at"] <= scored_to
    ]
    table = anomaly_eval.sweep(scores, truth, settings.bucket, Rules.from_settings(settings))

    print(f"\n{len(scores)} scored buckets from {_fmt_local(scored_from, settings)} "
          f"to {_fmt_local(scored_to, settings)}, {len(truth)} controlled events\n")
    print(_table(table))

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "anomaly_thresholds.csv", index=False)
    anomaly_eval.plot(table, args.out / "anomaly_thresholds.png")
    print(f"\nTable and plot saved in {args.out.resolve()}")


def evaluate_stability(args, settings: Settings) -> None:
    from energy_platform.evaluation import stability

    end = _local_time(args.until, settings) if args.until else datetime.now(timezone.utc)
    start = _local_time(args.since, settings) if args.since else end - timedelta(hours=args.hours)
    with db.connect(settings.database_url) as conn:
        circuit_id = _resolve_circuit(conn, args.circuit)
        circuit = queries.get_circuit(conn, circuit_id)
        report = stability.build_report(conn, circuit_id, start, end, settings.bucket)
    print(stability.format_report(report, circuit["name"], settings.local_timezone))


# Helpers

def _resolve_circuit(conn, circuit_id: int | None) -> int:
    known = queries.list_circuits(conn)
    if circuit_id is not None:
        if not any(c["id"] == circuit_id for c in known):
            raise UsageError(f"no circuit with id {circuit_id}")
        return circuit_id
    if len(known) == 1:
        return known[0]["id"]
    if not known:
        raise UsageError("no circuits yet; they appear when a device uploads its first samples")
    listing = ", ".join(f"{c['id']} ({c['name']})" for c in known)
    raise UsageError(f"several circuits exist, pick one with --circuit: {listing}")


def _local_time(text: str, settings: Settings) -> datetime:
    try:
        value = datetime.fromisoformat(text)
    except ValueError:
        raise UsageError(f"can't read {text!r} as a time; use e.g. '2026-11-20 02:00'") from None
    if value.tzinfo is None:
        value = value.replace(tzinfo=ZoneInfo(settings.local_timezone))
    return value.astimezone(timezone.utc)


def _fmt_local(ts, settings: Settings) -> str:
    return ts.astimezone(ZoneInfo(settings.local_timezone)).strftime("%Y-%m-%d %H:%M")


def _table(frame) -> str:
    return frame.to_string(index=False, float_format=lambda v: f"{v:.3f}")
