"""Forecast accuracy (proposal section 4-1) as a rolling-origin backtest.

The last `folds` periods of length `horizon` are forecast one after another, each by a
model trained only on the `training_days` before it - the same information the live
system would have had at that moment. Prophet is compared with two seasonal-naive
baselines: the value at the same time on the last fully known day, and a week earlier.
A forecaster that can't beat those isn't worth running.
"""

import math
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import pandas as pd

from energy_platform.analytics import forecasting
from energy_platform.evaluation import metrics
from energy_platform.localtime import LocalCalendar

MODELS = ("prophet", "naive_day", "naive_week")


@dataclass
class Backtest:
    predictions: pd.DataFrame  # one row per test bucket: fold, actual and one column per model
    by_fold: pd.DataFrame
    overall: pd.DataFrame


def backtest(history: pd.Series, calendar: LocalCalendar, bucket: timedelta, folds: int = 7,
             horizon: timedelta = timedelta(hours=24), training_days: int = 28,
             min_training_days: float = 3.0, mape_floor: float = 0.05) -> Backtest:
    """`history` is the mean current per bucket (UTC index), gaps allowed."""
    end = history.index[-1] + bucket
    cutoffs = [end - (folds - i) * horizon for i in range(folds)]
    if cutoffs[0] - history.index[0] < timedelta(days=min_training_days):
        raise ValueError(
            f"not enough history for {folds} folds of {horizon}: the first fold would train on "
            f"less than {min_training_days:g} days"
        )
    # Lag of the daily baseline: whole days, at least the horizon, so the values it uses
    # were already measured at the cutoff.
    day_lag = timedelta(days=math.ceil(horizon / timedelta(days=1)))

    parts = []
    for fold, cutoff in enumerate(cutoffs, start=1):
        train = history[(history.index >= cutoff - timedelta(days=training_days)) & (history.index < cutoff)]
        test = history[(history.index >= cutoff) & (history.index < cutoff + horizon)]
        if test.empty or len(train) < 2:
            continue
        forecast = forecasting.fit_and_forecast(train, test.index, calendar, bucket)
        parts.append(pd.DataFrame({
            "fold": fold,
            "actual": test.to_numpy(),
            "prophet": forecast.expected.to_numpy(),
            "naive_day": history.reindex(test.index - day_lag).to_numpy(),
            "naive_week": history.reindex(test.index - timedelta(days=7)).to_numpy(),
        }, index=test.index))
    if not parts:
        raise ValueError("no test data in the backtest period")

    predictions = pd.concat(parts)
    return Backtest(
        predictions=predictions,
        by_fold=_score(predictions, mape_floor, by_fold=True),
        overall=_score(predictions, mape_floor, by_fold=False),
    )


def _score(predictions: pd.DataFrame, mape_floor: float, by_fold: bool) -> pd.DataFrame:
    models = [m for m in MODELS if predictions[m].notna().any()]
    groups = predictions.groupby("fold") if by_fold else [("all", predictions)]
    rows = []
    for fold, part in groups:
        # Every model is scored on the same buckets, otherwise the numbers don't compare.
        part = part.dropna(subset=["actual", *models])
        if part.empty:
            continue
        for model in models:
            mape_pct, mape_points = metrics.mape(part["actual"], part[model], mape_floor)
            rows.append({
                "fold": fold,
                "model": model,
                "points": len(part),
                "mae_a": metrics.mae(part["actual"], part[model]),
                "rmse_a": metrics.rmse(part["actual"], part[model]),
                "mape_pct": mape_pct,
                "mape_points": mape_points,
            })
    return pd.DataFrame(rows)


def plot(result: Backtest, calendar: LocalCalendar, path: Path, folds_shown: int = 3) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    predictions = result.predictions
    shown = predictions[predictions["fold"] > predictions["fold"].max() - folds_shown]
    x = calendar.to_local(shown.index)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(x, shown["actual"], color="black", linewidth=1, label="measured")
    ax.plot(x, shown["prophet"], color="tab:blue", linewidth=1.6, label="Prophet")
    ax.plot(x, shown["naive_day"], color="tab:gray", linewidth=1, linestyle="--", label="same time, previous day")
    ax.set_ylabel("mean current per bucket (A)")
    ax.set_xlabel(f"local time ({calendar.timezone})")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
