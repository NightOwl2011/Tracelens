import json
import uuid

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from joblib import load
from sklearn.ensemble import IsolationForest

from ml.statistical_baseline import predict_anomalies

from database.repository import save_analysis_run


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

X_TEST_FILE = PROCESSED_DIR / "X_test.csv"
TEST_METADATA_FILE = PROCESSED_DIR / "test_metadata.csv"

BASELINE_PROFILE_FILE = (
    PROCESSED_DIR / "baseline_profile.json"
)

MODEL_FILE = ARTIFACTS_DIR / "isolation_forest.joblib"

CONFIG_FILE = (
    ARTIFACTS_DIR / "isolation_forest_config.json"
)


def execute_analysis(
    dataset_id: str,
    sample_size: int,
    random_state: int,
    feature_data: pd.DataFrame | None = None,
    split_name: str = "test",
):
    """
    Execute both existing anomaly detectors
    on a reproducible sample of prepared HDFS features.

    Ground-truth test labels are never loaded.
    """

         # ==========================================
    # LOAD REQUIRED ARTIFACTS
    # ==========================================

    required_files = [
        BASELINE_PROFILE_FILE,
        MODEL_FILE,
        CONFIG_FILE,
    ]

    # Prepared test files are needed only for the
    # existing test-split workflow.
    if feature_data is None:
        required_files.extend([
            X_TEST_FILE,
            TEST_METADATA_FILE,
        ])

    for file in required_files:
        if not file.is_file():
            raise FileNotFoundError(file)

    profile = json.loads(
        BASELINE_PROFILE_FILE.read_text(
            encoding="utf-8"
        )
    )

    model = load(MODEL_FILE)

    config = json.loads(
        CONFIG_FILE.read_text(
            encoding="utf-8"
        )
    )

    expected_features = config["feature_columns"]

    if config.get("feature_count") != len(expected_features):
        raise ValueError(
            "Model configuration feature count mismatch."
        )

    # ==========================================
    # SELECT INPUT SOURCE
    # ==========================================

    if feature_data is None:

        # Existing behaviour: use the prepared
        # held-out test split.
        X_test = pd.read_csv(X_TEST_FILE)

        metadata = pd.read_csv(
            TEST_METADATA_FILE,
            usecols=["BlockId"],
            dtype={"BlockId": "string"},
        )

    else:

        # New behaviour: use reconstructed raw-log features.
        if not isinstance(feature_data, pd.DataFrame):
            raise TypeError(
                "feature_data must be a Pandas DataFrame."
            )

        expected_input_columns = (
            ["BlockId"] + expected_features
        )

        if feature_data.columns.tolist() != expected_input_columns:
            raise ValueError(
                "Reconstructed feature columns do not match "
                "the expected BlockId + model feature schema."
            )

        # Keep identifiers separate from numerical features.
        metadata = (
            feature_data[["BlockId"]]
            .copy()
            .reset_index(drop=True)
        )

        metadata["BlockId"] = (
            metadata["BlockId"].astype("string")
        )

        X_test = (
            feature_data[expected_features]
            .copy()
            .reset_index(drop=True)
        )

    # ==========================================
    # VALIDATE INPUT
    # ==========================================

    if not split_name.strip():
        raise ValueError("split_name cannot be empty.")

    if len(X_test) != len(metadata):
        raise ValueError(
            "Test features and metadata are misaligned."
        )

    if X_test.empty:
        raise ValueError("No feature records available.")

    if sample_size > len(X_test):
        raise ValueError(
            f"Requested sample_size={sample_size}, "
            f"but only {len(X_test)} records are available."
        )

    if metadata["BlockId"].isna().any():
        raise ValueError("Missing BlockIds detected.")

    if metadata["BlockId"].duplicated().any():
        raise ValueError("Duplicate BlockIds detected.")

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in X_test.dtypes
    ):
        raise ValueError("Non-numerical features detected.")

    if X_test.isna().any().any():
        raise ValueError("Missing numerical values detected.")

    if not np.isfinite(
        X_test.to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite values detected.")

    if not isinstance(model, IsolationForest):
        raise TypeError("Invalid Isolation Forest artifact.")

    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Model feature schema is unavailable.")

    if list(model.feature_names_in_) != expected_features:
        raise ValueError("Saved model feature schema mismatch.")

    # Reproducibly select the requested sample.
    selected_indices = X_test.sample(
        n=sample_size,
        random_state=random_state,
    ).index

    sample_features = (
        X_test.loc[selected_indices]
        .reset_index(drop=True)
    )

    sample_metadata = (
        metadata.iloc[selected_indices]
        .reset_index(drop=True)
    )

    # ==========================================
    # DETECTOR 1: STATISTICAL BASELINE
    # ==========================================

    baseline_results = predict_anomalies(
        sample_features,
        profile,
    )

    baseline_predictions = (
        baseline_results["anomaly_prediction"]
    )

    baseline_normal = int(
        (baseline_predictions == "Normal").sum()
    )

    baseline_anomaly = int(
        (baseline_predictions == "Anomaly").sum()
    )

    # ==========================================
    # DETECTOR 2: ISOLATION FOREST
    # ==========================================

    raw_predictions = model.predict(
        sample_features
    )

    anomaly_scores = -model.score_samples(
        sample_features
    )

    decision_scores = model.decision_function(
        sample_features
    )

    isolation_predictions = np.where(
        raw_predictions == -1,
        "Anomaly",
        "Normal",
    )

    isolation_normal = int(
        (isolation_predictions == "Normal").sum()
    )

    isolation_anomaly = int(
        (isolation_predictions == "Anomaly").sum()
    )

    # ==========================================
    # COMBINE DETECTIONS
    # ==========================================

    run_id = str(uuid.uuid4())

    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    incidents_created = 0
    incidents = []

    for index in range(sample_size):

        statistical_prediction = str(
            baseline_predictions.iloc[index]
        )

        isolation_prediction = str(
            isolation_predictions[index]
        )

        # An incident is created if either detector flags it.
        if (
            statistical_prediction == "Anomaly"
            or isolation_prediction == "Anomaly"
        ):

            incident_id = str(uuid.uuid4())

            feature_values = {}

            for column in expected_features:

                value = float(
                    sample_features.iloc[index][column]
                )

                feature_values[column] = (
                    int(value)
                    if value.is_integer()
                    else value
                )

            incident = {
                "incident_id": incident_id,
                "run_id": run_id,
                "block_id": str(
                    sample_metadata.iloc[index]["BlockId"]
                ),
                "statistical_prediction": (
                    statistical_prediction
                ),
                "statistical_rule_count": int(
                    baseline_results.iloc[index][
                        "anomaly_rule_count"
                    ]
                ),
                "isolation_forest_prediction": (
                    isolation_prediction
                ),
                "anomaly_score": float(
                    anomaly_scores[index]
                ),
                "decision_function": float(
                    decision_scores[index]
                ),
                "features": feature_values,
                "created_at": created_at,
            }

            incidents.append(incident)

            incidents_created += 1

    # ==========================================
    # STRUCTURED RUN SUMMARY
    # ==========================================

    summary = {
        "records_processed": sample_size,

        "statistical_baseline": {
            "predicted_normal": baseline_normal,
            "predicted_anomaly": baseline_anomaly,
        },

        "isolation_forest": {
            "predicted_normal": isolation_normal,
            "predicted_anomaly": isolation_anomaly,
        },

        "incidents_created": incidents_created,
    }

    run_record = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "dataset_source": "LogHub HDFS_v1",
        "created_at": created_at,
        "summary": summary,
    }

    # ==========================================
# PERSIST DATA IN SQLITE
# ==========================================

    dataset_record = {
        "dataset_id": dataset_id,
        "dataset_source": "LogHub HDFS_v1",
        "split_name": split_name,
        "total_records": len(X_test),
        "feature_names": expected_features,
        "created_at": created_at,
    }

    save_analysis_run(
        dataset=dataset_record,
        run=run_record,
        sample_size=sample_size,
        random_state=random_state,
        incidents=incidents,
    )

    return run_record