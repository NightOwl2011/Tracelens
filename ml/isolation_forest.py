import json
from pathlib import Path

import pandas as pd
import sklearn
from joblib import dump
from sklearn.ensemble import IsolationForest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

X_TRAIN_FILE = PROCESSED_DIR / "X_train.csv"
TRAIN_METADATA_FILE = PROCESSED_DIR / "train_metadata.csv"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MODEL_FILE = ARTIFACTS_DIR / "isolation_forest.joblib"
CONFIG_FILE = ARTIFACTS_DIR / "isolation_forest_config.json"

RANDOM_STATE = 42
N_ESTIMATORS = 100

EXPECTED_FEATURE_COUNT = 30

FORBIDDEN_COLUMNS = {
    "BlockId",
    "anomaly_label",
    "Label",
    "Type",
}


def load_training_data():
    """
    Load numerical training features.

    Ground-truth labels and BlockIds are never
    included in the model input.
    """

    if not X_TRAIN_FILE.is_file():
        raise FileNotFoundError(X_TRAIN_FILE)

    if not TRAIN_METADATA_FILE.is_file():
        raise FileNotFoundError(TRAIN_METADATA_FILE)

    X_train = pd.read_csv(X_TRAIN_FILE)

    metadata = pd.read_csv(
        TRAIN_METADATA_FILE,
        dtype={
            "BlockId": "string",
            "anomaly_label": "string",
        },
    )

    if X_train.empty:
        raise ValueError("Training feature matrix is empty.")

    if len(X_train.columns) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} features, "
            f"found {len(X_train.columns)}."
        )

    if not X_train.columns.is_unique:
        raise ValueError("Duplicate feature columns detected.")

    forbidden = FORBIDDEN_COLUMNS.intersection(
        X_train.columns
    )

    if forbidden:
        raise ValueError(
            f"Forbidden model inputs detected: {forbidden}"
        )

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in X_train.dtypes
    ):
        raise ValueError("Non-numerical model features detected.")

    if X_train.isna().any().any():
        raise ValueError("Missing values in training features.")

    if X_train.isin(
        [float("inf"), float("-inf")]
    ).any().any():
        raise ValueError("Infinite values in training features.")

    if len(metadata) != len(X_train):
        raise ValueError("Training metadata row count mismatch.")

    if metadata["BlockId"].isna().any():
        raise ValueError("Missing training BlockIds.")

    if metadata["BlockId"].duplicated().any():
        raise ValueError("Duplicate training BlockIds.")

    if metadata["anomaly_label"].isna().any():
        raise ValueError("Missing training labels.")

    allowed_labels = {"Normal", "Anomaly"}

    if set(metadata["anomaly_label"].unique()) != allowed_labels:
        raise ValueError("Unexpected training labels.")

    normal_count = int(
        (metadata["anomaly_label"] == "Normal").sum()
    )

    anomaly_count = int(
        (metadata["anomaly_label"] == "Anomaly").sum()
    )

    # Calibrate contamination using training labels only.
    contamination = anomaly_count / len(metadata)

    if not 0 < contamination <= 0.5:
        raise ValueError("Invalid contamination value.")

    return X_train, normal_count, anomaly_count, contamination


def train_model(X_train, contamination):
    """
    Train Isolation Forest using numerical features only.
    """

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=contamination,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # Ground-truth labels are NOT passed to fit().
    model.fit(X_train)

    return model


def main():

    X_train, normal_count, anomaly_count, contamination = (
        load_training_data()
    )

    print("\n========== ISOLATION FOREST TRAINING ==========")

    print(f"Training records: {len(X_train):,}")
    print(f"Normal records: {normal_count:,}")
    print(f"Anomalous records: {anomaly_count:,}")

    print(f"Numerical features: {len(X_train.columns)}")

    print(
        f"Contamination: {contamination:.6f} "
        f"({contamination * 100:.3f}%)"
    )

    print(f"Number of trees: {N_ESTIMATORS}")
    print(f"Random state: {RANDOM_STATE}")

    print("\nFitting Isolation Forest...")

    model = train_model(
        X_train,
        contamination,
    )

    # Create the local artifact directory.
    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the trained model.
    dump(model, MODEL_FILE)

    # Save the exact training configuration.
    config = {
        "model": "IsolationForest",
        "n_estimators": N_ESTIMATORS,
        "contamination": contamination,
        "contamination_selection_rule": (
            "Training-set anomaly prevalence from train_metadata.csv"
        ),
        "random_state": RANDOM_STATE,
        "training_records": len(X_train),
        "normal_training_records": normal_count,
        "anomalous_training_records": anomaly_count,
        "feature_count": len(X_train.columns),
        "feature_columns": X_train.columns.tolist(),
        "fit_input": "X_train.csv only",
        "ground_truth_passed_to_fit": False,
        "test_set_used_for_training": False,
        "test_labels_used_for_threshold_selection": False,
        "scikit_learn_version": sklearn.__version__,
    }

    CONFIG_FILE.write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )

    print("\n========== TRAINING COMPLETE ==========")

    print("Model saved:", MODEL_FILE)
    print("Configuration saved:", CONFIG_FILE)


if __name__ == "__main__":
    main()