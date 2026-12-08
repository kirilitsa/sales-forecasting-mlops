"""Population Stability Index for feature drift between a reference and a recent window."""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-6, None), np.clip(cur, 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def drift_report(features: pd.DataFrame, columns: list[str], split: pd.Timestamp) -> pd.DataFrame:
    ref, cur = features[features["week"] < split], features[features["week"] >= split]
    rows = []
    for col in columns:
        a, b = ref[col].dropna().to_numpy(), cur[col].dropna().to_numpy()
        value = psi(a, b)
        status = "stable" if value < 0.1 else "watch" if value < 0.25 else "drifted"
        rows.append({"feature": col, "psi": round(value, 3), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)
