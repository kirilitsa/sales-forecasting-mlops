import numpy as np
import pandas as pd
import pytest

from salescast import backtest, trends
from salescast.data import ANOMALIES, CO_BREAK, generate
from salescast.drift import psi
from salescast.features import FEATURES, build_features
from salescast.models import GradientBoosting, SeasonalNaive


@pytest.fixture(scope="module")
def df():
    return generate()


def test_generator_is_deterministic_and_complete(df):
    again = generate()
    pd.testing.assert_frame_equal(df, again)
    assert df["store_id"].nunique() == 24 and df["week"].nunique() == 208
    assert df.groupby("store_id").size().eq(208).all()


def test_features_use_only_the_past(df):
    """Changing a week's sales must not change any feature on or before that week."""
    base = build_features(df)
    week = pd.Timestamp("2024-03-04")
    bumped = df.copy()
    bumped.loc[(bumped["store_id"] == 1) & (bumped["week"] == week), "sales"] *= 10
    after = build_features(bumped)
    mask = (base["store_id"] == 1) & (base["week"] <= week)
    pd.testing.assert_frame_equal(base.loc[mask, FEATURES[:-2]], after.loc[mask, FEATURES[:-2]])


def test_trend_analysis_finds_the_colorado_break(df):
    table = trends.state_trends(df).set_index("state")
    co = table.loc["CO"]
    assert co["break_week"] is not None
    assert abs((co["break_week"] - CO_BREAK).days) <= 21
    assert 8 <= co["level_shift_pct"] <= 16
    assert table.loc["AR", "annual_growth_pct"] < 0 < table.loc["MO", "annual_growth_pct"]
    assert table.drop(index="CO")["break_week"].isna().all()


def test_anomaly_detector_finds_exactly_the_planted_spikes(df):
    found = {(r.store_id, r.week.date().isoformat()) for r in trends.store_anomalies(df).itertuples()}
    assert found == {(sid, week) for sid, week, _ in ANOMALIES}


def test_metrics():
    assert backtest.wape([100, 100], [90, 110]) == pytest.approx(0.1)
    assert backtest.bias([100, 100], [110, 110]) == pytest.approx(0.1)


def test_psi_detects_a_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.05
    assert psi(a, rng.normal(1, 1, 5000)) > 0.25


def test_gradient_boosting_beats_the_seasonal_naive_baseline(df):
    small = df[df["store_id"] <= 8]
    metrics, _ = backtest.run(small, [SeasonalNaive(), GradientBoosting(calib_weeks=0)], n_folds=1)
    by = metrics.set_index("model")["wape"]
    assert by["gradient_boosting"] < by["seasonal_naive"]
