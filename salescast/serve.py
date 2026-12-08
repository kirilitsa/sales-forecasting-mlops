"""FastAPI service for the champion model.

    salescast-serve                       # uvicorn on :8000
    GET  /health                          liveness and which model is loaded
    GET  /model                           champion metadata (version, metrics, data fingerprint)
    POST /forecast  {"store_ids": [..], "horizon": 13}

The model is loaded once at startup. A forecast request is answered from the training
history kept alongside the model, so the service is self-contained in its container.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import registry
from .data import generate, holiday_flags

STATE: dict = {}


class ForecastRequest(BaseModel):
    store_ids: list[int] = Field(default_factory=list, description="Empty means every store")
    horizon: int = Field(13, ge=1, le=26)


class ForecastPoint(BaseModel):
    store_id: int
    week: str
    forecast: float
    lo: float | None = None
    hi: float | None = None


class ForecastResponse(BaseModel):
    model: str
    version: str
    points: list[ForecastPoint]


def future_frame(history: pd.DataFrame, store_ids: list[int], horizon: int) -> pd.DataFrame:
    last = history["week"].max()
    weeks = pd.date_range(last + pd.Timedelta(weeks=1), periods=horizon, freq="W-MON")
    cal = holiday_flags(weeks).drop(columns="week_of_year")
    stores = history.groupby("store_id")["state"].first().reset_index()
    if store_ids:
        stores = stores[stores["store_id"].isin(store_ids)]
    return stores.merge(pd.DataFrame({"week": weeks}), how="cross").assign(promo=False).merge(
        cal, left_on="week", right_index=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    meta = registry.champion()
    if meta is None:
        raise RuntimeError("No champion model registered. Run salescast-train first.")
    STATE["meta"] = meta
    STATE["model"] = registry.load(meta)
    STATE["history"] = generate()
    yield
    STATE.clear()


app = FastAPI(title="salescast", version=os.environ.get("SALESCAST_VERSION", "0.1.0"), lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": STATE["meta"]["name"], "version": STATE["meta"]["version"]}


@app.get("/model")
def model_info():
    return STATE["meta"]


@app.post("/forecast", response_model=ForecastResponse)
def forecast(req: ForecastRequest):
    history = STATE["history"]
    unknown = sorted(set(req.store_ids) - set(history["store_id"].unique()))
    if unknown:
        raise HTTPException(status_code=404, detail=f"Unknown store_id(s): {unknown}")
    future = future_frame(history, req.store_ids, req.horizon)
    fc = STATE["model"].predict(history, future)
    points = [ForecastPoint(store_id=int(r.store_id), week=r.week.date().isoformat(), forecast=round(float(r.forecast), 2),
                            lo=round(float(r.lo), 2) if "lo" in fc else None,
                            hi=round(float(r.hi), 2) if "hi" in fc else None) for r in fc.itertuples()]
    return ForecastResponse(model=STATE["meta"]["name"], version=STATE["meta"]["version"], points=points)


def main() -> None:
    import uvicorn
    uvicorn.run("salescast.serve:app", host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")))
