"""FastAPI service that predicts hourly bike rentals in Seoul."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from bike_demand import FEATURES, ROOT, build_features, predict_rentals

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "bike_demand.joblib"))


def load_model(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}. Run python train.py first.")
    artifact = joblib.load(path)
    if artifact.get("features") != FEATURES:
        raise ValueError("Model features do not match bike_demand.FEATURES.")
    return artifact


try:
    MODEL = load_model(MODEL_PATH)
    LOAD_ERROR = None
except (FileNotFoundError, ValueError) as exc:
    MODEL = None
    LOAD_ERROR = str(exc)

app = FastAPI(
    title="Seoul Bike Demand API",
    description="Predicts the number of public bikes rented in Seoul during one hour.",
    version="1.0.0",
)


class HourForecast(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "date": "2018-06-13",
                "hour": 18,
                "is_holiday": False,
                "functioning_day": True,
                "temperature_c": 26.0,
                "humidity_pct": 50,
                "wind_speed_ms": 2.0,
                "visibility_10m": 2000,
                "dew_point_c": 14.8,
                "solar_radiation_mj_m2": 1.2,
                "rainfall_mm": 0.0,
                "snowfall_cm": 0.0,
            }
        },
    )

    date: dt.date = Field(description="Calendar date in YYYY-MM-DD format")
    hour: int = Field(ge=0, le=23, description="Hour of the day, 0-23")
    is_holiday: bool = Field(default=False, description="True on a public holiday")
    functioning_day: bool = Field(default=True, description="False if the bike system is closed")
    temperature_c: float = Field(ge=-40, le=50)
    humidity_pct: float = Field(ge=0, le=100)
    wind_speed_ms: float = Field(ge=0, le=60)
    visibility_10m: float = Field(ge=0, le=2000, description="Visibility in units of 10 m, capped at 2000")
    dew_point_c: float = Field(ge=-60, le=40)
    solar_radiation_mj_m2: float = Field(ge=0, le=10)
    rainfall_mm: float = Field(default=0.0, ge=0, le=300)
    snowfall_cm: float = Field(default=0.0, ge=0, le=200)


class DemandPrediction(BaseModel):
    predicted_rentals: float
    demand_level: Literal["closed", "low", "medium", "high"]


def _require_model() -> dict:
    if MODEL is None:
        raise HTTPException(status_code=503, detail=LOAD_ERROR)
    return MODEL


@app.get("/health")
def health() -> dict:
    model = _require_model()
    return {"status": "ok", "model": model["model_name"]}


@app.post("/predict", response_model=DemandPrediction)
def predict(request: HourForecast) -> DemandPrediction:
    model = _require_model()
    if not request.functioning_day:
        return DemandPrediction(predicted_rentals=0.0, demand_level="closed")

    record = request.model_dump()
    record["date"] = pd.Timestamp(record["date"])
    record["is_holiday"] = int(record["is_holiday"])
    features = build_features(pd.DataFrame([record]))
    rentals = float(predict_rentals(model["pipeline"], features)[0])

    levels = model["demand_levels"]
    if rentals < levels["low_below"]:
        level = "low"
    elif rentals >= levels["high_from"]:
        level = "high"
    else:
        level = "medium"
    return DemandPrediction(predicted_rentals=round(rentals, 1), demand_level=level)
