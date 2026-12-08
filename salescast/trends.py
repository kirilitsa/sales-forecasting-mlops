"""Trend detection with statsmodels.

For each state's weekly sales:
* STL splits the series into trend, a 52-week season and a residual.
* The trend's growth rate comes from an OLS fit on time with HAC (Newey-West) standard
  errors, so autocorrelation in weekly data doesn't fake significance.
* A sup-F (Andrews) structural break test scans every candidate week in the middle 70%
  of the deseasonalized series for a shift in level and slope, and compares the largest
  Chow F statistic to Andrews' 5% critical value.
* For each store, weeks more than 6 robust standard deviations from what level, season
  and promotions explain are flagged as anomalies (likely data-entry errors).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.seasonal import STL

# Andrews (1993), Table 1: 5% critical value for a break in 2 parameters with 15% trimming.
SUP_F_CRITICAL_5PCT = 11.70


@dataclass
class TrendResult:
    series: str
    annual_growth_pct: float
    growth_ci_low: float
    growth_ci_high: float
    p_value: float
    break_week: pd.Timestamp | None
    break_f: float
    level_shift_pct: float | None
    growth_ex_break_pct: float


def decompose(y: pd.Series, period: int = 52):
    return STL(np.log(y), period=period, robust=True).fit()


def trend_growth(trend: pd.Series) -> tuple[float, float, float, float]:
    """Annual growth of a log-trend, with a HAC 95% interval and p-value."""
    t = np.arange(len(trend)) / 52.0
    X = sm.add_constant(t)
    fit = sm.OLS(trend.to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": 13})
    slope, (lo, hi) = fit.params[1], fit.conf_int()[1]
    return (np.exp(slope) - 1) * 100, (np.exp(lo) - 1) * 100, (np.exp(hi) - 1) * 100, float(fit.pvalues[1])


def sup_f_break(y: np.ndarray, trim: float = 0.15) -> tuple[int, float]:
    """Largest Chow F over candidate breaks, for a change in intercept and slope."""
    n = len(y)
    t = np.arange(n, dtype=float)
    X = np.column_stack([np.ones(n), t])
    rss_full = np.sum((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2)
    best_k, best_f = -1, -np.inf
    for k in range(int(n * trim), int(n * (1 - trim))):
        rss = 0.0
        for seg in (slice(0, k), slice(k, n)):
            Xs, ys = X[seg], y[seg]
            rss += np.sum((ys - Xs @ np.linalg.lstsq(Xs, ys, rcond=None)[0]) ** 2)
        f = ((rss_full - rss) / 2) / (rss / (n - 4))
        if f > best_f:
            best_k, best_f = k, f
    return best_k, float(best_f)


def analyze_series(name: str, y: pd.Series) -> TrendResult:
    res = decompose(y)
    growth, lo, hi, p = trend_growth(pd.Series(res.trend, index=y.index))
    deseason = np.log(y.to_numpy()) - np.asarray(res.seasonal)
    k, f = sup_f_break(deseason)
    brk, shift, underlying = None, None, growth
    if f > SUP_F_CRITICAL_5PCT:
        brk = y.index[k]
        # Size the shift with a regression: trend + a step at the break week. The slope of
        # that regression is the underlying growth once the one-off jump is taken out.
        t = np.arange(len(deseason)) / 52.0
        X = np.column_stack([np.ones_like(t), t, (np.arange(len(t)) >= k).astype(float)])
        params = sm.OLS(deseason, X).fit().params
        shift = (np.exp(params[2]) - 1) * 100
        underlying = (np.exp(params[1]) - 1) * 100
    return TrendResult(name, round(growth, 2), round(lo, 2), round(hi, 2), p, brk, round(f, 1),
                       None if shift is None else round(shift, 1), round(underlying, 2))


def state_trends(df: pd.DataFrame) -> pd.DataFrame:
    weekly = df.groupby(["state", "week"])["sales"].sum()
    out = [analyze_series(state, weekly.loc[state]) for state in weekly.index.get_level_values(0).unique()]
    return pd.DataFrame([r.__dict__ for r in out]).rename(columns={"series": "state"})


def store_anomalies(df: pd.DataFrame, threshold: float = 6.0) -> pd.DataFrame:
    """Flag store-weeks that no known driver explains.

    Expected log sales = the store's local level (centered 9-week rolling median, which a
    single spike can't move) + the chain-wide week-of-year profile (which also carries the
    holiday weeks) + the median promotion lift. Residuals are scored with a robust z
    (median and MAD per store), so a few outliers can't hide themselves by inflating the spread.
    """
    d = df.sort_values(["store_id", "week"]).reset_index(drop=True)
    log_sales = np.log(d["sales"])
    level = log_sales.groupby(d["store_id"]).transform(lambda s: s.rolling(9, center=True, min_periods=5).median())
    ratio = log_sales - level
    woy = d["week"].dt.isocalendar().week.astype(int).to_numpy()
    profile = ratio[~d["promo"]].groupby(woy[~d["promo"].to_numpy()]).median()
    resid = ratio - pd.Series(woy).map(profile).to_numpy()
    resid = resid - np.where(d["promo"], np.nanmedian(resid[d["promo"]]), 0.0)
    center = resid.groupby(d["store_id"]).transform("median")
    spread = resid.groupby(d["store_id"]).transform(lambda s: np.median(np.abs(s - s.median()))) * 1.4826
    z = (resid - center) / spread
    hits = d.loc[np.abs(z) > threshold, ["store_id", "state", "week", "sales"]].copy()
    hits["robust_z"] = z[np.abs(z) > threshold].round(1)
    return hits.reset_index(drop=True)
