import json

import pytest
from fastapi.testclient import TestClient

from salescast import registry
from salescast.data import generate
from salescast.models import GradientBoosting


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    df = generate()
    df = df[df["store_id"] <= 6]
    model = GradientBoosting(calib_weeks=0).fit(df)
    meta = registry.register(model, {"wape": 0.08}, df, root=root)
    assert registry.promote(meta, root=root)
    return root, meta


def test_promotion_only_when_better(trained):
    root, meta = trained
    worse = dict(meta, version="worse", metrics={"wape": 0.20})
    assert registry.promote(worse, root=root) is False
    assert json.loads((root / "champion.json").read_text())["version"] == meta["version"]


def test_registered_model_round_trips(trained):
    root, meta = trained
    model = registry.load(meta, root=root)
    assert model.name == "gradient_boosting"
    assert meta["data_fingerprint"] and meta["trained_through"] == "2025-12-22"


def test_api_serves_forecasts(trained, monkeypatch):
    root, _ = trained
    monkeypatch.setattr(registry, "ROOT", root)
    from salescast import serve

    with TestClient(serve.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/forecast", json={"store_ids": [1, 2], "horizon": 4})
        assert r.status_code == 200
        points = r.json()["points"]
        assert len(points) == 8
        assert all(p["lo"] <= p["forecast"] <= p["hi"] for p in points)
        assert client.post("/forecast", json={"store_ids": [999]}).status_code == 404
        assert client.post("/forecast", json={"horizon": 99}).status_code == 422
