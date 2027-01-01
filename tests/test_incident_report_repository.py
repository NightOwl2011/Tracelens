
import pytest

import database.connection as connection_module
from database.repository import (
    get_incident,
    list_incidents,
)

from api.schemas.incident import IncidentResponse
from database.schema import initialize_database

from database.repository import (
    save_analysis_run,
    update_incident_report,
    get_incident_report,
)


@pytest.fixture
def sample_incident(tmp_path, monkeypatch):

    test_db = tmp_path / "test_tracelens.db"

    monkeypatch.setattr(
        connection_module,
        "DATABASE_PATH",
        test_db,
    )

    initialize_database()

    timestamp = "2026-12-26T12:00:00+00:00"

    dataset = {
        "dataset_id": "test_dataset",
        "dataset_source": "LogHub HDFS_v1",
        "split_name": "test",
        "total_records": 1,
        "feature_names": ["trace_length"],
    }

    run = {
        "run_id": "test_run",
        "created_at": timestamp,
        "summary": {
            "records_processed": 1,
            "incidents_created": 1,
            "statistical_baseline": {
                "predicted_normal": 0,
                "predicted_anomaly": 1,
            },
            "isolation_forest": {
                "predicted_normal": 0,
                "predicted_anomaly": 1,
            },
        },
    }

    incident = {
        "incident_id": "test_incident",
        "block_id": "blk_123",
        "statistical_prediction": "Anomaly",
        "statistical_rule_count": 1,
        "isolation_forest_prediction": "Anomaly",
        "anomaly_score": 0.9,
        "decision_function": -0.1,
        "features": {"trace_length": 2},
        "created_at": timestamp,
    }

    save_analysis_run(
        dataset=dataset,
        run=run,
        sample_size=1,
        random_state=42,
        incidents=[incident],
    )

    return incident["incident_id"]


def test_save_and_retrieve_generated_report(sample_incident):

    report = {
        "summary": "An anomalous block was detected.",
        "evidence_assessment": "sufficient",
        "evidence": [
            {"evidence_id": "detector.baseline"}
        ],
        "possible_causes": [],
        "suggested_checks": [],
        "uncertainty": "Root cause is not confirmed.",
    }

    update_incident_report(
        sample_incident,
        status="generated",
        report=report,
    )

    result = get_incident_report(sample_incident)

    assert result["status"] == "generated"
    assert result["report"] == report
    assert result["error_message"] is None


def test_save_failed_report(sample_incident):

    update_incident_report(
        sample_incident,
        status="failed",
        error_message="Provider timeout",
    )

    result = get_incident_report(sample_incident)

    assert result["status"] == "failed"
    assert result["report"] is None
    assert result["error_message"] == "Provider timeout"


def test_unknown_incident_returns_none():

    assert get_incident_report(
        "unknown-incident"
    ) is None


def test_invalid_status_is_rejected(sample_incident):

    with pytest.raises(ValueError):

        update_incident_report(
            sample_incident,
            status="pending",
        )


def test_generated_report_requires_data(sample_incident):

    with pytest.raises(ValueError):

        update_incident_report(
            sample_incident,
            status="generated",
        )
def test_incident_retrieval_includes_persisted_report(
    sample_incident,
):

    report = {
        "summary": "An unusual HDFS block pattern was detected.",
        "evidence_assessment": "insufficient",
        "evidence": [],
        "source_references": [],
        "possible_causes": [],
        "suggested_checks": [],
        "uncertainty": "There is insufficient evidence to establish a root cause.",
    }

    update_incident_report(
        sample_incident,
        status="generated",
        report=report,
    )

    # Verify individual incident retrieval.
    incident = get_incident(sample_incident)

    assert incident is not None

    assert incident["report_status"] == "generated"

    assert incident["report"] == report

    # Verify that the API schema accepts the complete record.
    response = IncidentResponse(**incident)

    assert response.incident_id == sample_incident

    assert response.report_status == "generated"

    assert response.report.summary == report["summary"]

    # Verify that incident history also includes report data.
    incidents = list_incidents(run_id="test_run")

    assert len(incidents) == 1

    assert incidents[0]["report_status"] == "generated"

    assert incidents[0]["report"] == report