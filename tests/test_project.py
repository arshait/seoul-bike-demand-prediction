import json

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import predict
from bike_demand import (
    DATA_PATH,
    DATA_SHA256,
    FEATURES,
    ROOT,
    TARGET,
    build_features,
    clean,
    file_sha256,
    load_raw,
    predict_rentals,
    regression_metrics,
    split_by_week,
)
from test_client import EXAMPLE

client = TestClient(predict.app)


def test_dataset_is_the_original_uci_file():
    assert file_sha256(DATA_PATH) == DATA_SHA256
    raw = load_raw()
    assert raw.shape == (8760, 14)
    assert raw.isna().sum().sum() == 0


def test_cleaning_and_features():
    data = clean(load_raw())
    assert (data["functioning_day"] == "Yes").all()
    features = build_features(data)
    assert list(features.columns) == FEATURES
    assert TARGET not in features.columns
    assert (features["season"] == data["season"]).all()
    assert features["humidity_pct"].isna().sum() == 17


def test_weeks_do_not_overlap_between_splits():
    train, validation, test = split_by_week(clean(load_raw()))
    weeks = [set(part["week"]) for part in (train, validation, test)]
    assert not weeks[0] & weeks[1]
    assert not weeks[0] & weeks[2]
    assert not weeks[1] & weeks[2]
    assert sum(map(len, (train, validation, test))) == 8465


def test_saved_model_matches_reported_metrics():
    artifact = joblib.load(ROOT / "models" / "bike_demand.joblib")
    _, _, test = split_by_week(clean(load_raw()))
    predictions = predict_rentals(artifact["pipeline"], build_features(test))
    reported = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert np.isclose(regression_metrics(test[TARGET], predictions)["rmse"], reported["test"]["rmse"])
    assert (predictions >= 0).all()


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "hist_gradient_boosting"}


def test_predict_is_valid_and_repeatable():
    first = client.post("/predict", json=EXAMPLE)
    assert first.status_code == 200
    body = first.json()
    assert set(body) == {"predicted_rentals", "demand_level"}
    assert body["predicted_rentals"] > 0
    assert body["demand_level"] in {"low", "medium", "high"}
    assert client.post("/predict", json=EXAMPLE).json() == body


def test_api_matches_direct_model_call():
    record = dict(EXAMPLE, date=pd.Timestamp(EXAMPLE["date"]), is_holiday=0)
    direct = predict_rentals(predict.MODEL["pipeline"], build_features(pd.DataFrame([record])))[0]
    assert client.post("/predict", json=EXAMPLE).json()["predicted_rentals"] == round(float(direct), 1)


def test_closed_system_returns_zero():
    body = client.post("/predict", json=dict(EXAMPLE, functioning_day=False)).json()
    assert body == {"predicted_rentals": 0.0, "demand_level": "closed"}


def test_invalid_requests_are_rejected():
    assert client.post("/predict", json={"hour": 8}).status_code == 422
    assert client.post("/predict", json=dict(EXAMPLE, hour=24)).status_code == 422
    assert client.post("/predict", json=dict(EXAMPLE, humidity_pct=150)).status_code == 422
    assert client.post("/predict", json=dict(EXAMPLE, unknown=1)).status_code == 422
