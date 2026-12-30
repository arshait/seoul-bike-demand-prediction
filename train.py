"""Train the selected Seoul bike demand model and save it.

Usage:
    python train.py
    python train.py --data data/seoul_bike_sharing.csv --model models/bike_demand.joblib
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np

from bike_demand import (
    DATA_PATH,
    DATA_SHA256,
    FEATURES,
    ROOT,
    SEED,
    TARGET,
    build_features,
    clean,
    file_sha256,
    load_raw,
    make_pipeline,
    predict_rentals,
    regression_metrics,
    split_by_week,
)

# Chosen in notebook.ipynb by the lowest validation RMSE.
MODEL_NAME = "hist_gradient_boosting"
MODEL_PARAMS = {"learning_rate": 0.06, "max_leaf_nodes": 15}

LOGGER = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Seoul bike demand model.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "bike_demand.joblib")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        raw = load_raw(args.data)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    if file_sha256(args.data) != DATA_SHA256:
        LOGGER.warning("Dataset checksum differs from the original UCI file.")

    data = clean(raw)
    train, validation, test = split_by_week(data)
    LOGGER.info("Rows: train=%d validation=%d test=%d", len(train), len(validation), len(test))

    x_train = build_features(train)
    x_val = build_features(validation)
    x_test = build_features(test)

    pipeline = make_pipeline(MODEL_NAME, **MODEL_PARAMS)
    pipeline.fit(x_train, train[TARGET])

    test_pred = predict_rentals(pipeline, x_test)
    metrics = {
        "model": MODEL_NAME,
        "params": MODEL_PARAMS,
        "seed": SEED,
        "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "train": regression_metrics(train[TARGET], predict_rentals(pipeline, x_train)),
        "validation": regression_metrics(validation[TARGET], predict_rentals(pipeline, x_val)),
        "test": regression_metrics(test[TARGET], test_pred),
    }
    low, high = (float(v) for v in np.quantile(train[TARGET], [1 / 3, 2 / 3]))
    artifact = {
        "pipeline": pipeline,
        "model_name": MODEL_NAME,
        "features": FEATURES,
        "demand_levels": {"low_below": low, "high_from": high},
    }
    metrics["demand_levels"] = artifact["demand_levels"]

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model, compress=3)
    reloaded = joblib.load(args.model)["pipeline"]
    diff = float(np.max(np.abs(predict_rentals(reloaded, x_test) - test_pred)))
    if diff > 1e-8:
        raise SystemExit(f"Reloaded model predictions differ by {diff}")
    metrics["reload_max_difference"] = diff

    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    for part in ("train", "validation", "test"):
        m = metrics[part]
        LOGGER.info("%-10s RMSE %.2f  MAE %.2f  R2 %.3f", part, m["rmse"], m["mae"], m["r2"])
    LOGGER.info("Saved model to %s", args.model)


if __name__ == "__main__":
    main()
