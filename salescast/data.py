"""Synthetic weekly store sales with the structure real retail data has.

24 stores in 6 states, 208 weeks (2022 to 2025). Each state has its own growth rate,
Arkansas is in slow decline, and Colorado has a level shift in July 2024 (think a price
increase or a new fleet contract). On top of that: a two-peak tire season (spring and
late fall), holiday dips, promotion weeks known in advance, multiplicative noise and a
handful of data-entry spikes for the anomaly detector to find.

Everything is seeded, so the same call always returns the same frame.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

START = "2022-01-03"
N_WEEKS = 208

STATES = {
    # state: (stores, annual growth)
    "WI": (5, 0.04),
    "MO": (4, 0.07),
    "OK": (4, 0.02),
    "AR": (3, -0.03),
    "CO": (4, 0.05),
    "IA": (4, 0.01),
}
CO_BREAK = pd.Timestamp("2024-07-01")
CO_SHIFT = 0.12
ANOMALIES = [(7, "2023-03-13", 2.6), (15, "2024-09-23", 0.25), (21, "2025-05-12", 2.2)]


def holiday_flags(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Weeks containing Thanksgiving, Christmas and the Fourth of July."""
    iso = dates.isocalendar()
    week = iso.week.to_numpy()
    month, day = dates.month.to_numpy(), dates.day.to_numpy()
    end = dates + pd.Timedelta(days=6)
    christmas = np.array([(d <= pd.Timestamp(d.year, 12, 25) <= e) for d, e in zip(dates, end, strict=True)])
    july4 = np.array([(d <= pd.Timestamp(d.year, 7, 4) <= e) for d, e in zip(dates, end, strict=True)])
    thanksgiving = (month == 11) & (day >= 22) & (day <= 28)
    return pd.DataFrame(
        {"week_of_year": week, "is_christmas": christmas, "is_july4": july4, "is_thanksgiving": thanksgiving},
        index=dates,
    )


def season_index(week_of_year: np.ndarray) -> np.ndarray:
    """Tire demand: a spring peak around week 16 and a bigger winter-tire peak around week 45."""
    w = week_of_year.astype(float)
    return 1 + 0.22 * np.exp(-(((w - 16) / 3.0) ** 2)) + 0.30 * np.exp(-(((w - 45) / 3.5) ** 2))


def generate(seed: int = 7, n_weeks: int = N_WEEKS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, periods=n_weeks, freq="W-MON")
    cal = holiday_flags(dates)
    seas = season_index(cal["week_of_year"].to_numpy())
    holiday = 1 - 0.22 * cal["is_christmas"] - 0.10 * cal["is_thanksgiving"] - 0.08 * cal["is_july4"]
    years = np.arange(n_weeks) / 52.0

    rows, store_id = [], 0
    for state, (n_stores, growth) in STATES.items():
        for _ in range(n_stores):
            store_id += 1
            base = rng.uniform(18_000, 60_000)
            trend = (1 + growth) ** years
            shift = np.where((state == "CO") & (dates >= CO_BREAK), 1 + CO_SHIFT, 1.0)
            promo = rng.random(n_weeks) < 0.08
            lift = np.where(promo, 1.12, 1.0)
            noise = rng.lognormal(0, 0.07, n_weeks)
            sales = base * trend * shift * seas * holiday.to_numpy() * lift * noise
            for d, p, s in zip(dates, promo, sales, strict=True):
                rows.append((store_id, state, d, bool(p), float(s)))

    df = pd.DataFrame(rows, columns=["store_id", "state", "week", "promo", "sales"])
    for sid, week, factor in ANOMALIES:
        mask = (df["store_id"] == sid) & (df["week"] == pd.Timestamp(week))
        df.loc[mask, "sales"] *= factor
    df = df.merge(cal.drop(columns="week_of_year"), left_on="week", right_index=True)
    df["sales"] = df["sales"].round(2)
    return df.sort_values(["store_id", "week"]).reset_index(drop=True)
