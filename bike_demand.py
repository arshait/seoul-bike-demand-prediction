"""Data preparation, features, and model definitions for Seoul bike demand."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "seoul_bike_sharing.csv"
DATA_URL = "https://archive.ics.uci.edu/static/public/560/data.csv"
DATA_SHA256 = "e392e3be042e7c0e58b48329a777206acb7f3400da95ee7cf405da5eb99d283e"

COLUMN_NAMES = {
    "Date": "date",
    "Rented Bike Count": "rentals",
    "Hour": "hour",
    "Temperature": "temperature_c",
    "Humidity": "humidity_pct",
    "Wind speed": "wind_speed_ms",
    "Visibility": "visibility_10m",
    "Dew point temperature": "dew_point_c",
    "Solar Radiation": "solar_radiation_mj_m2",
    "Rainfall": "rainfall_mm",
    "Snowfall": "snowfall_cm",
    "Seasons": "season",
    "Holiday": "holiday",
    "Functioning Day": "functioning_day",
}

TARGET = "rentals"
WEATHER_FEATURES = [
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "visibility_10m",
    "dew_point_c",
    "solar_radiation_mj_m2",
    "rainfall_mm",
    "snowfall_cm",
]
NUMERIC_FEATURES = [
    "hour",
    "day_of_week",
    "is_holiday",
    "is_day_off",
    *WEATHER_FEATURES,
    "is_raining",
    "is_snowing",
]
CATEGORICAL_FEATURES = ["season", "hour_daytype"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

SEASON_BY_MONTH = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Download it from {DATA_URL}")
    frame = pd.read_csv(path)
    missing = sorted(set(COLUMN_NAMES) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    frame = frame.rename(columns=COLUMN_NAMES)
    frame["date"] = pd.to_datetime(frame["date"], format="%d/%m/%Y")
    return frame


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep operating hours and mark impossible zero humidity as missing."""
    data = frame.loc[frame["functioning_day"] == "Yes"].copy()
    data["humidity_pct"] = data["humidity_pct"].astype(float)
    data.loc[data["humidity_pct"] <= 0, "humidity_pct"] = np.nan
    data["is_holiday"] = (data["holiday"] == "Holiday").astype(int)
    return data.reset_index(drop=True)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create model inputs from date, hour, holiday flag, and weather."""
    out = pd.DataFrame(index=frame.index)
    dates = pd.to_datetime(frame["date"])
    out["hour"] = frame["hour"].astype(int)
    out["day_of_week"] = dates.dt.day_of_week.astype(int)
    out["is_holiday"] = frame["is_holiday"].astype(int)
    out["is_day_off"] = ((out["day_of_week"] >= 5) | (out["is_holiday"] == 1)).astype(int)
    for column in WEATHER_FEATURES:
        out[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    out.loc[out["humidity_pct"] <= 0, "humidity_pct"] = np.nan
    out["is_raining"] = (out["rainfall_mm"] > 0).astype(int)
    out["is_snowing"] = (out["snowfall_cm"] > 0).astype(int)
    out["season"] = dates.dt.month.map(SEASON_BY_MONTH).astype(object)
    daytype = np.where(out["is_day_off"] == 1, "off", "work")
    out["hour_daytype"] = pd.Series(out["hour"].astype(str) + "_" + daytype, index=frame.index).astype(object)
    return out[FEATURES]


def week_id(dates: pd.Series) -> pd.Series:
    start = pd.Timestamp("2017-11-27")  # Monday before the first recorded day
    return ((pd.to_datetime(dates) - start).dt.days // 7).astype(int)


def split_by_week(data: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assign whole weeks to train/validation/test, balanced within each season."""
    data = data.copy()
    data["week"] = week_id(data["date"])
    data["season_calc"] = data["date"].dt.month.map(SEASON_BY_MONTH)
    week_season = data.groupby("week")["season_calc"].agg(lambda s: s.value_counts().index[0])
    rng = np.random.default_rng(seed)
    assignment: dict[int, str] = {}
    for season in ["Winter", "Spring", "Summer", "Autumn"]:
        weeks = week_season.index[week_season == season].to_numpy().copy()
        rng.shuffle(weeks)
        n_hold = max(1, round(len(weeks) * 0.2))
        for week in weeks[:n_hold]:
            assignment[int(week)] = "test"
        for week in weeks[n_hold:2 * n_hold]:
            assignment[int(week)] = "validation"
        for week in weeks[2 * n_hold:]:
            assignment[int(week)] = "train"
    part = data["week"].map(assignment)
    data = data.drop(columns="season_calc")
    return tuple(data.loc[part == name].reset_index(drop=True) for name in ("train", "validation", "test"))


def preprocessor(scale: bool) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def make_pipeline(name: str, **params) -> Pipeline:
    if name == "ridge":
        model, scale = Ridge(random_state=SEED), True
    elif name == "decision_tree":
        model, scale = DecisionTreeRegressor(random_state=SEED), False
    elif name == "random_forest":
        model, scale = RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=-1), False
    elif name == "hist_gradient_boosting":
        model, scale = HistGradientBoostingRegressor(max_iter=400, random_state=SEED, early_stopping=False), False
    elif name == "xgboost":
        from xgboost import XGBRegressor  # training-only dependency

        model, scale = XGBRegressor(
            n_estimators=400, subsample=0.8, colsample_bytree=0.8,
            objective="reg:squarederror", tree_method="hist",
            random_state=SEED, n_jobs=4,
        ), False
    else:
        raise ValueError(f"Unknown model: {name}")
    model.set_params(**params)
    return Pipeline([("preprocess", preprocessor(scale)), ("model", model)])


SEARCH_GRIDS = {
    "ridge": {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
    "decision_tree": {"model__max_depth": [6, 10, 14, None], "model__min_samples_leaf": [5, 20]},
    "random_forest": {"model__max_depth": [12, None], "model__min_samples_leaf": [1, 3], "model__max_features": [0.3, 0.5]},
    "hist_gradient_boosting": {"model__learning_rate": [0.03, 0.06, 0.1], "model__max_leaf_nodes": [8, 15, 31]},
    "xgboost": {"model__learning_rate": [0.03, 0.06, 0.1], "model__max_depth": [3, 4, 6]},
}


def predict_rentals(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    return np.clip(pipeline.predict(features), 0, None)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
