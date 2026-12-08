"""Rolling-origin backtesting.

Each fold trains on everything before an origin week and forecasts the next `horizon`
weeks, the way the model would actually be used. Folds step through the final year so
every season gets tested.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

FUTURE_COLS = ["store_id", "state", "week", "promo", "is_christmas", "is_thanksgiving", "is_july4"]


def wape(actual, forecast) -> float:
    actual, forecast = np.asarray(actual), np.asarray(forecast)
    return float(np.sum(np.abs(actual - forecast)) / np.sum(np.abs(actual)))


def bias(actual, forecast) -> float:
    actual, forecast = np.asarray(actual), np.asarray(forecast)
    return float(np.sum(forecast - actual) / np.sum(actual))


def mase(actual, forecast, history: pd.DataFrame) -> float:
    """Scaled by the in-sample error of a 52-week seasonal naive forecast."""
    scale = []
    for _, g in history.groupby("store_id"):
        s = g.sort_values("week")["sales"].to_numpy()
        scale.append(np.mean(np.abs(s[52:] - s[:-52])))
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(forecast))) / np.mean(scale))


def origins(df: pd.DataFrame, n_folds: int = 4, horizon: int = 13) -> list[pd.Timestamp]:
    weeks = sorted(df["week"].unique())
    return [weeks[len(weeks) - horizon * (n_folds - i)] for i in range(n_folds)]


def run(df: pd.DataFrame, models, n_folds: int = 4, horizon: int = 13) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-fold metrics, all forecasts)."""
    metrics, forecasts = [], []
    for origin in origins(df, n_folds, horizon):
        history = df[df["week"] < origin]
        end = origin + pd.Timedelta(weeks=horizon)
        test = df[(df["week"] >= origin) & (df["week"] < end)]
        for model in models:
            t0 = time.perf_counter()
            model.fit(history)
            fc = model.predict(history, test[FUTURE_COLS])
            seconds = time.perf_counter() - t0
            merged = test[["store_id", "week", "sales"]].merge(fc, on=["store_id", "week"])
            row = {
                "model": model.name, "origin": origin.date().isoformat(),
                "wape": wape(merged["sales"], merged["forecast"]),
                "bias": bias(merged["sales"], merged["forecast"]),
                "mase": mase(merged["sales"], merged["forecast"], history),
                "seconds": round(seconds, 1),
            }
            if "lo" in merged:
                row["coverage_80"] = float(((merged["sales"] >= merged["lo"]) & (merged["sales"] <= merged["hi"])).mean())
            metrics.append(row)
            forecasts.append(merged.assign(model=model.name, origin=origin))
    return pd.DataFrame(metrics), pd.concat(forecasts, ignore_index=True)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    agg = metrics.groupby("model").agg(
        wape=("wape", "mean"), mase=("mase", "mean"), bias=("bias", "mean"), seconds=("seconds", "sum"))
    if "coverage_80" in metrics:
        agg["coverage_80"] = metrics.groupby("model")["coverage_80"].mean()
    return agg.sort_values("wape")
