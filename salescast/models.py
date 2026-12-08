"""Forecasting models behind one interface: fit(history) and predict(history, future).

* SeasonalNaive    last year's same week; the baseline everything has to beat
* ETS              statsmodels Holt-Winters per store (damped additive trend, 52-week season, on logs)
* GradientBoosting scikit-learn HistGradientBoosting global model across all stores, with
                   conformalized quantile regression for a calibrated 80% interval
* NeuralNet        TensorFlow/Keras MLP global model (optional; needs the [tf] extra)
* Ensemble         geometric mean of GradientBoosting and NeuralNet, with the GBM's calibrated interval

The global models forecast recursively: each predicted week is written back into the
history so the next week's lag features can be built, for every store at once.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .features import FEATURES, build_features, store_levels, training_rows

CATEGORICAL = [FEATURES.index("state_code")]


class SeasonalNaive:
    name = "seasonal_naive"

    def fit(self, history: pd.DataFrame):
        return self

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
        out = future[["store_id", "week"]].copy()
        last = history.set_index(["store_id", "week"])["sales"]
        out["forecast"] = [last.get((s, w - pd.Timedelta(weeks=52)), np.nan) for s, w in zip(out.store_id, out.week, strict=True)]
        return out


class ETS:
    name = "ets"

    def fit(self, history: pd.DataFrame):
        self.models = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for sid, g in history.groupby("store_id"):
                y = np.log(g.sort_values("week")["sales"].to_numpy())
                self.models[sid] = ExponentialSmoothing(
                    y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=52,
                    initialization_method="estimated").fit(optimized=True)
        return self

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for sid, g in future.groupby("store_id"):
            g = g.sort_values("week")
            fc = np.exp(self.models[sid].forecast(len(g)))
            parts.append(pd.DataFrame({"store_id": sid, "week": g["week"].to_numpy(), "forecast": fc}))
        return pd.concat(parts, ignore_index=True)


class _GlobalRecursive:
    """Shared recursive forecasting loop for the global models."""

    def _predict_matrix(self, X: np.ndarray) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
        frame = pd.concat([history, future.assign(sales=np.nan)], ignore_index=True)
        frame = frame.sort_values(["store_id", "week"]).reset_index(drop=True)
        weeks = sorted(future["week"].unique())
        outputs = {k: {} for k in ("forecast", "lo", "hi")}
        for week in weeks:
            # Only the last 53 weeks of history are needed for any feature; keep the frame small.
            window = frame[frame["week"] > week - pd.Timedelta(weeks=60)]
            feats = build_features(window, self.levels)
            rows = feats[feats["week"] == week]
            preds = self._predict_matrix(rows[FEATURES].to_numpy(dtype=float))
            frame.loc[rows.index, "sales"] = np.exp(preds["mid"])
            for key, src in (("forecast", "mid"), ("lo", "lo"), ("hi", "hi")):
                if src in preds:
                    outputs[key].update(dict(zip(rows.index, np.exp(preds[src]), strict=True)))
        out = frame.loc[list(outputs["forecast"].keys()), ["store_id", "week"]].copy()
        out["forecast"] = list(outputs["forecast"].values())
        if outputs["lo"]:
            out["lo"] = [outputs["lo"][i] for i in out.index]
            out["hi"] = [outputs["hi"][i] for i in out.index]
        return out.sort_values(["store_id", "week"]).reset_index(drop=True)


class GradientBoosting(_GlobalRecursive):
    """Global HistGradientBoosting model with conformalized quantile intervals.

    Quantile models for the 10th and 90th percentiles give the raw interval. Recursive
    forecasting compounds error, so those raw intervals run narrow. Conformalized quantile
    regression (CQR) fixes that: hold out the last `calib_weeks`, forecast them recursively
    exactly as in production, measure how far actuals fall outside the raw interval, and
    widen every future interval by the (1 - alpha) quantile of those misses.
    """

    name = "gradient_boosting"
    FUTURE_COLS = ["store_id", "state", "week", "promo", "is_christmas", "is_thanksgiving", "is_july4"]

    def __init__(self, intervals: bool = True, calib_weeks: int = 13, alpha: float = 0.2, random_state: int = 0):
        self.intervals = intervals
        self.calib_weeks = calib_weeks
        self.alpha = alpha
        self.random_state = random_state
        self.q = 0.0

    def _model(self, loss: str, quantile: float | None = None) -> HistGradientBoostingRegressor:
        kw = {"quantile": quantile} if quantile is not None else {}
        return HistGradientBoostingRegressor(
            loss=loss, max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
            l2_regularization=0.1, categorical_features=CATEGORICAL, random_state=self.random_state, **kw)

    def _fit_core(self, history: pd.DataFrame) -> None:
        self.levels = store_levels(history)
        rows = training_rows(history, self.levels)
        X, y = rows[FEATURES].to_numpy(dtype=float), rows["target"].to_numpy()
        self.mid = self._model("squared_error").fit(X, y)
        if self.intervals:
            self.lo = self._model("quantile", self.alpha / 2).fit(X, y)
            self.hi = self._model("quantile", 1 - self.alpha / 2).fit(X, y)

    def fit(self, history: pd.DataFrame):
        self.q = 0.0
        if self.intervals and self.calib_weeks:
            cut = history["week"].max() - pd.Timedelta(weeks=self.calib_weeks - 1)
            train, calib = history[history["week"] < cut], history[history["week"] >= cut]
            self._fit_core(train)
            fc = self.predict(train, calib[self.FUTURE_COLS]).merge(calib[["store_id", "week", "sales"]])
            y = np.log(fc["sales"].to_numpy())
            scores = np.maximum(np.log(fc["lo"].to_numpy()) - y, y - np.log(fc["hi"].to_numpy()))
            n = len(scores)
            level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
            self.q = float(np.quantile(scores, level, method="higher"))
        self._fit_core(history)
        return self

    def _predict_matrix(self, X):
        out = {"mid": self.mid.predict(X)}
        if self.intervals:
            out["lo"] = self.lo.predict(X) - self.q
            out["hi"] = self.hi.predict(X) + self.q
        return out


class NeuralNet(_GlobalRecursive):
    name = "neural_net"

    def __init__(self, epochs: int = 60, seed: int = 0):
        self.epochs, self.seed = epochs, seed

    def _build(self, n_features: int):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf
        tf.keras.utils.set_random_seed(self.seed)
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(n_features,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.1),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1),
        ])
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="huber")
        return model

    def _design(self, X: np.ndarray) -> np.ndarray:
        # One-hot the state code; standardize everything else with training statistics.
        state = X[:, CATEGORICAL[0]].astype(int)
        num = np.delete(X, CATEGORICAL, axis=1)
        num = (num - self.mu) / self.sigma
        return np.hstack([num, np.eye(6)[state]])

    def fit(self, history: pd.DataFrame):
        self.levels = store_levels(history)
        rows = training_rows(history, self.levels)
        X, y = rows[FEATURES].to_numpy(dtype=float), rows["target"].to_numpy()
        num = np.delete(X, CATEGORICAL, axis=1)
        self.mu, self.sigma = num.mean(0), num.std(0) + 1e-9
        self.y_mu, self.y_sigma = y.mean(), y.std()
        Z = self._design(X)
        self.model = self._build(Z.shape[1])
        import tensorflow as tf
        stop = tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)
        self.model.fit(Z, (y - self.y_mu) / self.y_sigma, epochs=self.epochs, batch_size=64,
                       validation_split=0.15, callbacks=[stop], verbose=0)
        return self

    def _predict_matrix(self, X):
        z = self.model.predict(self._design(X), verbose=0).ravel()
        return {"mid": z * self.y_sigma + self.y_mu}


class Ensemble:
    """Geometric mean of the gradient boosting and neural net forecasts.

    The two models make different mistakes (trees split on thresholds, the network
    interpolates smoothly), so averaging cancels part of each one's error. The GBM's
    calibrated interval is carried over, re-centred on the ensemble forecast.
    """

    name = "ensemble"

    def __init__(self):
        self.gbm, self.nn = GradientBoosting(), NeuralNet()

    def fit(self, history: pd.DataFrame):
        self.gbm.fit(history)
        self.nn.fit(history)
        return self

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
        g = self.gbm.predict(history, future)
        n = self.nn.predict(history, future).rename(columns={"forecast": "nn"})
        out = g.merge(n[["store_id", "week", "nn"]], on=["store_id", "week"])
        ens = np.sqrt(out["forecast"] * out["nn"])
        ratio = ens / out["forecast"]
        out["lo"], out["hi"], out["forecast"] = out["lo"] * ratio, out["hi"] * ratio, ens
        return out.drop(columns="nn")


def tensorflow_available() -> bool:
    try:
        import tensorflow  # noqa: F401
        return True
    except Exception:
        return False


def all_models() -> list:
    models = [SeasonalNaive(), ETS(), GradientBoosting()]
    if tensorflow_available():
        models += [NeuralNet(), Ensemble()]
    return models
