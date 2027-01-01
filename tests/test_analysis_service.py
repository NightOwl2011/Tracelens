import json

import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import IsolationForest

import api.services.analysis as analysis_service


@pytest.fixture
def feature_columns():

    return (
        ["trace_length", "unique_event_count"]
        + [f"E{i}" for i in range(1, 22)]
        + [f"E{i}" for i in range(23, 30)]
    )


def test_analysis_accepts_reconstructed_features(
    tmp_path,
    monkeypatch,
    feature_columns,
):

    rng = np.random.default_rng(42)

    # Create a small numerical training matrix.
    training_data = pd.DataFrame(
        rng.integers(
            0,
            10,
            size=(40, len(feature_columns)),
        ),
        columns=feature_columns,
    )

    # Train a temporary Isolation Forest for this test.
    model = IsolationForest(
        n_estimators=20,
        random_state=42,
    )

    model.fit(training_data)

    # Prepare temporary artifact files.
    profile_path = tmp_path / "baseline_profile.json"
    model_path = tmp_path / "isolation_forest.joblib"
    config_path = tmp_path / "isolation_forest_config.json"

    profile = {
        "trace_length_lower": 1,
        "trace_length_upper": 100,
        "unique_events_lower": 1,
        "unique_events_upper": 29,
        "unseen_events": [],
    }

    profile_path.write_text(
        json.dumps(profile),
        encoding="utf-8",
    )

    config_path.write_text(
        json.dumps({
            "feature_count": len(feature_columns),
            "feature_columns": feature_columns,
        }),
        encoding="utf-8",
    )

    model_path.touch()

    # Point the service towards the temporary artifacts.
    monkeypatch.setattr(
        analysis_service,
        "BASELINE_PROFILE_FILE",
        profile_path,
    )

    monkeypatch.setattr(
        analysis_service,
        "MODEL_FILE",
        model_path,
    )

    monkeypatch.setattr(
        analysis_service,
        "CONFIG_FILE",
        config_path,
    )

    # Deliberately unavailable: the new input mode
    # must not need X_test.csv or test_metadata.csv.
    monkeypatch.setattr(
        analysis_service,
        "X_TEST_FILE",
        tmp_path / "missing_X_test.csv",
    )

    monkeypatch.setattr(
        analysis_service,
        "TEST_METADATA_FILE",
        tmp_path / "missing_metadata.csv",
    )

    monkeypatch.setattr(
        analysis_service,
        "load",
        lambda _: model,
    )

    saved = {}

    def fake_save_analysis_run(**kwargs):
        saved.update(kwargs)

    monkeypatch.setattr(
        analysis_service,
        "save_analysis_run",
        fake_save_analysis_run,
    )

    # Simulate reconstructed raw-log features.
    feature_data = training_data.head(12).copy()

    feature_data.insert(
        0,
        "BlockId",
        [f"blk_demo_{i}" for i in range(12)],
    )

    # Execute the existing analysis service using
    # the newly supplied feature frame.
    result = analysis_service.execute_analysis(
        dataset_id="hdfs_raw_full",
        sample_size=8,
        random_state=42,
        feature_data=feature_data,
        split_name="raw_log_inference",
    )

    assert result["dataset_id"] == "hdfs_raw_full"

    assert result["summary"]["records_processed"] == 8

    assert saved["dataset"]["split_name"] == "raw_log_inference"

    assert saved["dataset"]["total_records"] == 12

    assert saved["sample_size"] == 8

    assert saved["random_state"] == 42

    assert len(saved["incidents"]) == (
        result["summary"]["incidents_created"]
    )

    assert saved["dataset"]["feature_names"] == feature_columns

    assert "anomaly_label" not in saved["dataset"]["feature_names"]