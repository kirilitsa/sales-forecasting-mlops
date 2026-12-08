"""Training pipeline: data -> trend analysis -> backtest -> champion -> registry -> reports.

    salescast-train                 full run (4 folds, every model)
    salescast-train --quick         CI smoke run (1 fold, no neural net)

Writes reports/ (markdown, CSV and charts) and registers the winning model in models/.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import backtest, registry, trends
from .data import generate
from .drift import drift_report
from .features import build_features
from .models import ETS, GradientBoosting, SeasonalNaive, all_models

REPORTS = Path(os.environ.get("SALESCAST_REPORTS", "reports"))
INK, MUTED, MINT, ORANGE, RED = "#1b2a3a", "#6b7a8c", "#1aa58a", "#e8772e", "#d64550"


def _table(df: pd.DataFrame, floats: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else floats.format(v))
            elif v is pd.NaT or (isinstance(v, float) and np.isnan(v)):
                cells.append("")
            elif isinstance(v, pd.Timestamp):
                cells.append(v.date().isoformat())
            else:
                cells.append("" if v is None else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def chart_trends(df: pd.DataFrame, trend_table: pd.DataFrame, path: Path) -> None:
    weekly = df.groupby(["state", "week"])["sales"].sum()
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for ax, state in zip(axes.ravel(), trend_table["state"], strict=True):
        y = weekly.loc[state]
        res = trends.decompose(y)
        ax.plot(y.index, y.values / 1000, color="#c9d3de", lw=1)
        ax.plot(y.index, np.exp(res.trend) / 1000 * np.exp(res.seasonal.mean()), color=MINT, lw=2)
        row = trend_table[trend_table["state"] == state].iloc[0]
        if row["break_week"] is not None and not pd.isna(row["break_week"]):
            ax.axvline(row["break_week"], color=ORANGE, ls="--", lw=1.2)
        ax.set_title(f"{state}  {row['annual_growth_pct']:+.1f}%/yr", fontsize=10, color=INK, loc="left")
        ax.tick_params(labelsize=8, colors=MUTED)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.supylabel("weekly sales ($K)", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_backtest(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3))
    s = summary.sort_values("wape", ascending=False)
    colors = [MINT if i == len(s) - 1 else "#c9d3de" for i in range(len(s))]
    ax.barh(s.index, s["wape"] * 100, color=colors)
    for i, v in enumerate(s["wape"] * 100):
        ax.text(v + 0.1, i, f"{v:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_xlabel("WAPE, mean of 4 rolling folds (lower is better)", fontsize=9, color=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_forecast(df: pd.DataFrame, fc: pd.DataFrame, store_id: int, path: Path) -> None:
    hist = df[df["store_id"] == store_id].tail(78)
    f = fc[fc["store_id"] == store_id]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(hist["week"], hist["sales"] / 1000, color=INK, lw=1.2, label="actual")
    ax.plot(f["week"], f["forecast"] / 1000, color=MINT, lw=2, label="forecast")
    if "lo" in f:
        ax.fill_between(f["week"], f["lo"] / 1000, f["hi"] / 1000, color=MINT, alpha=0.18, label="80% interval")
    ax.set_ylabel("$K", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="1 fold and no neural net (for CI)")
    args = parser.parse_args(argv)
    REPORTS.mkdir(parents=True, exist_ok=True)

    df = generate()
    print(f"data: {df['store_id'].nunique()} stores, {df['week'].nunique()} weeks, {len(df):,} rows")

    trend_table = trends.state_trends(df)
    anomalies = trends.store_anomalies(df)
    print("trends:\n", trend_table[["state", "annual_growth_pct", "p_value", "break_week", "break_f", "level_shift_pct"]])
    print(f"anomalies flagged: {len(anomalies)}")

    models = [SeasonalNaive(), ETS(), GradientBoosting()] if args.quick else all_models()
    folds = 1 if args.quick else 4
    metrics, forecasts = backtest.run(df, models, n_folds=folds)
    summary = backtest.summarize(metrics)
    print("backtest:\n", summary)

    best = summary.index[0]
    final = {m.name: m for m in models}[best]
    final.fit(df)
    meta = registry.register(final, {k: float(v) for k, v in summary.loc[best].items()}, df)
    promoted = registry.promote(meta)
    print(f"champion: {best} v{meta['version']} ({'promoted' if promoted else 'kept existing champion'})")

    # A forward forecast from the GBM (it carries intervals) for the report chart.
    last = df["week"].max()
    future_weeks = pd.date_range(last + pd.Timedelta(weeks=1), periods=13, freq="W-MON")
    from .data import holiday_flags
    cal = holiday_flags(future_weeks).drop(columns="week_of_year")
    stores = df.groupby("store_id")["state"].first().reset_index()
    future = stores.merge(pd.DataFrame({"week": future_weeks}), how="cross").assign(promo=False)
    future = future.merge(cal, left_on="week", right_index=True)
    gbm = final if best == "gradient_boosting" else GradientBoosting().fit(df)
    forward = gbm.predict(df, future)

    feats = build_features(df)
    drift = drift_report(feats, ["lag_1", "roll_13", "yoy_ratio", "promo"], pd.Timestamp("2025-01-01"))

    trend_table.to_csv(REPORTS / "trends.csv", index=False)
    anomalies.to_csv(REPORTS / "anomalies.csv", index=False)
    metrics.to_csv(REPORTS / "backtest_folds.csv", index=False)
    summary.to_csv(REPORTS / "backtest_summary.csv")
    chart_trends(df, trend_table, REPORTS / "trends.png")
    chart_backtest(summary, REPORTS / "backtest.png")
    chart_forecast(df, forward, 17, REPORTS / "forecast_store17.png")

    md = ["# Model report", "",
          f"Data: {df['store_id'].nunique()} stores, {df['week'].nunique()} weeks, fingerprint `{meta['data_fingerprint']}`.", "",
          "## State trends (STL + HAC OLS + sup-F break test)", "",
          _table(trend_table.drop(columns=["p_value"]).assign(p_value=trend_table["p_value"].map(lambda p: f"{p:.1e}")), "{:.2f}"),
          "", "![trends](trends.png)", "",
          f"## Anomalies (robust z > 6 after level, season and promotions): {len(anomalies)}", "", _table(anomalies, "{:.1f}"), "",
          f"## Backtest ({folds} rolling folds x 13 weeks)", "", _table(summary.reset_index()), "",
          "![backtest](backtest.png)", "",
          f"Champion: **{best}**, version `{meta['version']}`.", "",
          "## Forward forecast, store 17 (Colorado)", "", "![forecast](forecast_store17.png)", "",
          "## Feature drift, 2025 vs 2022-2024 (PSI)", "", _table(drift), ""]
    (REPORTS / "model_report.md").write_text("\n".join(md))
    return {"summary": summary, "trends": trend_table, "anomalies": anomalies, "champion": meta, "drift": drift}


def main(argv=None) -> None:
    """Console entry point. Returns None so the shell sees exit code 0 on success."""
    run(argv)


if __name__ == "__main__":
    main()
