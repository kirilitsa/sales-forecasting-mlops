"""Feature engineering for the global (all-stores) models.

Every feature for week t uses only sales from weeks before t, plus calendar and promotion
facts that are known in advance. That makes the same function usable for training and for
recursive forecasting, where predicted weeks are fed back in as history.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 4, 52)
FEATURES = [
    *[f"lag_{k}" for k in LAGS],
    "roll_4", "roll_13", "yoy_ratio",
    "woy_sin1", "woy_cos1", "woy_sin2", "woy_cos2",
    "promo", "is_christmas", "is_thanksgiving", "is_july4",
    "store_level", "state_code",
]
STATE_CODES = {"WI": 0, "MO": 1, "OK": 2, "AR": 3, "CO": 4, "IA": 5}


def store_levels(df: pd.DataFrame) -> pd.Series:
    """Log of each store's average weekly sales over its first 52 weeks: a fixed scale feature."""
    first_year = df.sort_values("week").groupby("store_id").head(52)
    return np.log(first_year.groupby("store_id")["sales"].mean())


def build_features(df: pd.DataFrame, levels: pd.Series | None = None) -> pd.DataFrame:
    """df has store_id, state, week, promo, holiday flags and sales (NaN for future weeks).

    `levels` comes from store_levels() on the training history, so the store scale feature
    is identical at training and forecast time.
    """
    df = df.sort_values(["store_id", "week"]).copy()
    log_sales = np.log(df["sales"])
    g = log_sales.groupby(df["store_id"])
    for k in LAGS:
        df[f"lag_{k}"] = g.shift(k)
    lag1 = df["lag_1"].groupby(df["store_id"])
    df["roll_4"] = lag1.transform(lambda s: s.rolling(4, min_periods=4).mean())
    df["roll_13"] = lag1.transform(lambda s: s.rolling(13, min_periods=13).mean())
    df["yoy_ratio"] = df["lag_1"] - g.shift(53)
    woy = df["week"].dt.isocalendar().week.astype(float).to_numpy()
    for h in (1, 2):
        df[f"woy_sin{h}"] = np.sin(2 * np.pi * h * woy / 52.18)
        df[f"woy_cos{h}"] = np.cos(2 * np.pi * h * woy / 52.18)
    df["store_level"] = df["store_id"].map(store_levels(df) if levels is None else levels)
    df["state_code"] = df["state"].map(STATE_CODES).astype(int)
    for col in ("promo", "is_christmas", "is_thanksgiving", "is_july4"):
        df[col] = df[col].astype(int)
    df["target"] = log_sales
    return df


def training_rows(df: pd.DataFrame, levels: pd.Series | None = None) -> pd.DataFrame:
    feats = build_features(df, levels)
    return feats.dropna(subset=[*FEATURES, "target"])
