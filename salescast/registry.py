"""A small file-based model registry.

models/<name>/<version>/  holds the fitted model and metadata.json (metrics, data
fingerprint, library versions, git commit). models/champion.json points at the version
that serves traffic. A new model is promoted only if its backtest WAPE beats the current
champion's, so a bad retrain can't silently replace a good model.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import statsmodels

from . import __version__

ROOT = Path(os.environ.get("SALESCAST_MODELS", "models"))


def data_fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip() or None
    except Exception:
        return os.environ.get("GITHUB_SHA", "")[:7] or None


def register(model, metrics: dict, df: pd.DataFrame, root: Path | None = None) -> dict:
    root = Path(root or ROOT)
    version = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    path = root / model.name / version
    path.mkdir(parents=True, exist_ok=True)
    nn = model if model.name == "neural_net" else getattr(model, "nn", None)
    if nn is not None:
        # Keras models are saved in their own format; the rest of the object pickles normally.
        nn.model.save(path / "keras.keras")
        keras_model, nn.model = nn.model, None
        joblib.dump(model, path / "model.joblib")
        nn.model = keras_model
    else:
        joblib.dump(model, path / "model.joblib")
    meta = {
        "name": model.name, "version": version, "package_version": __version__,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "git_sha": _git_sha(),
        "data_fingerprint": data_fingerprint(df), "trained_through": df["week"].max().date().isoformat(),
        "rows": len(df), "metrics": metrics,
        "libraries": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                      "statsmodels": statsmodels.__version__},
    }
    (path / "metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def champion(root: Path | None = None) -> dict | None:
    root = Path(root or ROOT)
    f = root / "champion.json"
    return json.loads(f.read_text()) if f.exists() else None


def promote(meta: dict, root: Path | None = None, metric: str = "wape") -> bool:
    root = Path(root or ROOT)
    current = champion(root)
    if current and current["metrics"][metric] <= meta["metrics"][metric]:
        return False
    (root / "champion.json").write_text(json.dumps(meta, indent=2))
    return True


def load(meta: dict, root: Path | None = None):
    root = Path(root or ROOT)
    path = root / meta["name"] / meta["version"]
    model = joblib.load(path / "model.joblib")
    if (path / "keras.keras").exists():
        import tensorflow as tf
        nn = model if meta["name"] == "neural_net" else model.nn
        nn.model = tf.keras.models.load_model(path / "keras.keras")
    return model
