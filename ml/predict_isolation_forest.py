import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
from sklearn.ensemble import IsolationForest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MODEL_FILE = ARTIFACTS_DIR / "isolation_forest.joblib"
CONFIG_FILE = ARTIFACTS_DIR / "isolation_forest_config.json"

X_TEST_FILE = PROCESSED_DIR / "X_test.csv"
TEST_METADATA_FILE = PROCESSED_DIR / "test_metadata.csv"

OUTPUT_FILE = PROCESSED_DIR / "isolation_forest_predictions.csv"


def load_test_features():

    X_test = pd.read_csv(X_TEST_FILE)

    # Load identifiers only. Do not load test labels.
    metadata = pd.read_csv(
        TEST_METADATA_FILE,
        usecols=["BlockId"],
        dtype={"BlockId": "string"},
    )

    config = json.loads(
        CONFIG_FILE.read_text(encoding="utf-8")
    )

    expected_features = config["feature_columns"]

    if X_test.columns.tolist() != expected_features:
        raise ValueError("Test feature columns do not match training.")

    if len(X_test) != len(metadata):
        raise ValueError("Test metadata row count mismatch.")

    if metadata["BlockId"].isna().any():
        raise ValueError("Missing test BlockIds.")

    if metadata["BlockId"].duplicated().any():
        raise ValueError("Duplicate test BlockIds.")

    if X_test.empty:
        raise ValueError("Test matrix is empty.")

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in X_test.dtypes
    ):
        raise ValueError("Non-numerical test features detected.")

    if X_test.isna().any().any():
        raise ValueError("Missing test feature values.")

    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite test feature values.")

    return X_test, metadata


def generate_predictions(model, X_test, metadata):

    raw_predictions = model.predict(X_test)

    raw_scores = model.score_samples(X_test)

    decision_scores = model.decision_function(X_test)

    # Convert Scikit-learn predictions to project labels.
    predictions = [
        "Anomaly" if prediction == -1 else "Normal"
        for prediction in raw_predictions
    ]

    # Higher scores now indicate greater anomaly severity.
    anomaly_scores = -raw_scores

    results = pd.DataFrame({
        "BlockId": metadata["BlockId"],
        "prediction": predictions,
        "raw_prediction": raw_predictions,
        "anomaly_score": anomaly_scores,
        "decision_function": decision_scores,
    })

    return results


def main():

    if not MODEL_FILE.is_file():
        raise FileNotFoundError(MODEL_FILE)

    if not CONFIG_FILE.is_file():
        raise FileNotFoundError(CONFIG_FILE)

    X_test, metadata = load_test_features()

    model = load(MODEL_FILE)

    if not isinstance(model, IsolationForest):
        raise TypeError("Saved model is not an IsolationForest.")

    print("\n========== ISOLATION FOREST PREDICTIONS ==========")

    print(f"Test records: {len(X_test):,}")
    print(f"Numerical features: {len(X_test.columns)}")

    print("\nGenerating predictions...")

    results = generate_predictions(
        model,
        X_test,
        metadata,
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\n========== PREDICTION SUMMARY ==========")

    print(results["prediction"].value_counts())

    print("\nAnomaly score statistics:")

    print(
        results["anomaly_score"].describe().round(5)
    )

    print("\nDecision function statistics:")

    print(
        results["decision_function"].describe().round(5)
    )

    print("\nPrediction file saved:", OUTPUT_FILE)

    print("\nTest ground-truth labels were not accessed.")


if __name__ == "__main__":
    main()