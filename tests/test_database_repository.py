import json
import sqlite3

import pytest

import database.connection as connection_module

from database.connection import get_connection
from database.repository import (
    register_dataset,
    save_analysis_run,
)
from database.schema import initialize_database


@pytest.fixture
def test_database(tmp_path, monkeypatch):

    database_path = tmp_path / "test_tracelens.db"

    monkeypatch.setattr(
        connection_module,
        "DATABASE_PATH",
        database_path,
    )

    initialize_database()

    return database_path


def sample_dataset():

    return {
        "dataset_id": "test_dataset",
        "dataset_source": "LogHub HDFS_v1",
        "split_name": "test",
        "total_records": 10,
        "feature_names": [
            "trace_length",
            "unique_event_count",
        ],
    }


def sample_run():

    return {
        "run_id": "test_run",
        "created_at": "2027-01-01T10:00:00+00:00",
        "completed_at": "2027-01-01T10:01:00+00:00",
        "summary": {
            "records_processed": 3,
            "incidents_created": 1,
            "statistical_baseline": {
                "predicted_normal": 1,
                "predicted_anomaly": 2,
            },
            "isolation_forest": {
                "predicted_normal": 2,
                "predicted_anomaly": 1,
            },
        },
    }


def sample_incident(
    incident_id="test_incident",
    block_id="blk_123",
):

    return {
        "incident_id": incident_id,
        "block_id": block_id,
        "statistical_prediction": "Anomaly",
        "statistical_rule_count": 2,
        "isolation_forest_prediction": "Anomaly",
        "anomaly_score": 0.9,
        "decision_function": -0.1,
        "features": {
            "trace_length": 25,
            "unique_event_count": 8,
        },
        "created_at": "2027-01-01T10:01:00+00:00",
    }


def test_register_dataset_persists_metadata(test_database):

    dataset = sample_dataset()

    register_dataset(dataset)

    with get_connection() as connection:

        row = connection.execute(
            """
            SELECT *
            FROM datasets
            WHERE dataset_id = ?
            """,
            (dataset["dataset_id"],),
        ).fetchone()

    assert row is not None
    assert row["dataset_source"] == dataset["dataset_source"]
    assert row["split_name"] == dataset["split_name"]
    assert row["total_records"] == 10
    assert row["feature_count"] == 2

    assert json.loads(row["feature_names_json"]) == (
        dataset["feature_names"]
    )


def test_register_dataset_updates_existing_metadata(test_database):

    dataset = sample_dataset()

    register_dataset(dataset)

    updated_dataset = {
        **dataset,
        "split_name": "raw_log_inference",
        "total_records": 20,
        "feature_names": [
            "trace_length",
            "unique_event_count",
            "E1",
        ],
    }

    register_dataset(updated_dataset)

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT *
            FROM datasets
            WHERE dataset_id = ?
            """,
            (dataset["dataset_id"],),
        ).fetchall()

    assert len(rows) == 1

    row = rows[0]

    assert row["split_name"] == "raw_log_inference"
    assert row["total_records"] == 20
    assert row["feature_count"] == 3

    assert json.loads(row["feature_names_json"]) == (
        updated_dataset["feature_names"]
    )


def test_save_analysis_run_persists_all_related_records(test_database):

    dataset = sample_dataset()
    run = sample_run()
    incident = sample_incident()

    save_analysis_run(
        dataset=dataset,
        run=run,
        sample_size=3,
        random_state=42,
        incidents=[incident],
    )

    with get_connection() as connection:

        dataset_row = connection.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?",
            (dataset["dataset_id"],),
        ).fetchone()

        run_row = connection.execute(
            "SELECT * FROM analysis_runs WHERE run_id = ?",
            (run["run_id"],),
        ).fetchone()

        anomaly_row = connection.execute(
            "SELECT * FROM anomaly_results WHERE run_id = ?",
            (run["run_id"],),
        ).fetchone()

        report_row = connection.execute(
            """
            SELECT *
            FROM incident_reports
            WHERE incident_id = ?
            """,
            (incident["incident_id"],),
        ).fetchone()

    assert dataset_row is not None

    assert run_row["dataset_id"] == dataset["dataset_id"]
    assert run_row["status"] == "completed"
    assert run_row["sample_size"] == 3
    assert run_row["random_state"] == 42
    assert run_row["records_processed"] == 3

    assert run_row["statistical_anomaly"] == 2
    assert run_row["isolation_forest_anomaly"] == 1
    assert run_row["incidents_created"] == 1

    assert anomaly_row["block_id"] == incident["block_id"]
    assert anomaly_row["prediction"] == "Anomaly"
    assert anomaly_row["statistical_rule_count"] == 2

    assert json.loads(anomaly_row["features_json"]) == (
        incident["features"]
    )

    assert report_row["anomaly_result_id"] == anomaly_row["result_id"]
    assert report_row["status"] == "pending"
    assert report_row["report_json"] is None


def test_save_analysis_run_rolls_back_on_duplicate_block(
    test_database,
):

    dataset = sample_dataset()
    run = sample_run()

    incidents = [
        sample_incident(
            incident_id="incident_001",
            block_id="blk_duplicate",
        ),
        sample_incident(
            incident_id="incident_002",
            block_id="blk_duplicate",
        ),
    ]

    with pytest.raises(sqlite3.IntegrityError):

        save_analysis_run(
            dataset=dataset,
            run=run,
            sample_size=3,
            random_state=42,
            incidents=incidents,
        )

    # The failed transaction must leave no partial records.
    with get_connection() as connection:

        counts = {}

        for table in (
            "datasets",
            "analysis_runs",
            "anomaly_results",
            "incident_reports",
        ):

            counts[table] = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

    assert counts == {
        "datasets": 0,
        "analysis_runs": 0,
        "anomaly_results": 0,
        "incident_reports": 0,
    }