from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.routes.analysis as analysis_routes

import pytest


@pytest.fixture
def client():

    test_app = FastAPI()

    test_app.include_router(
        analysis_routes.router
    )

    return TestClient(test_app)


def sample_pipeline_result():

    return {
        "run_id": "run_test_123",
        "dataset_id": "hdfs_raw_full",
        "dataset_source": "LogHub HDFS_v1",
        "created_at": "2027-01-01T00:00:00+00:00",

        "summary": {
            "records_processed": 2,

            "statistical_baseline": {
                "predicted_normal": 1,
                "predicted_anomaly": 1,
            },

            "isolation_forest": {
                "predicted_normal": 1,
                "predicted_anomaly": 1,
            },

            "incidents_created": 1,
        },

        "reconstruction": {
            "blocks_reconstructed": 575061,
            "model_feature_count": 30,
            "canonical_matrix_match": True,
            "cache_hit": True,
        },

        "report_generation": {
            "status": "completed",
            "incidents_requested": 1,
            "reports_generated": 1,
            "reports_failed": 0,
        },

        "reports": [
            {
                "incident_id": "incident_test_123",
                "status": "generated",

                "report": {
                    "summary": "An unusual HDFS block pattern was detected.",
                    "evidence_assessment": "insufficient",
                    "evidence": [],
                    "source_references": [],
                    "possible_causes": [],
                    "suggested_checks": [],
                    "uncertainty": "The available evidence is insufficient to establish a root cause.",
                },
            }
        ],
    }


def test_pipeline_endpoint_returns_complete_result(
    client,
    monkeypatch,
):

    captured = {}

    def fake_pipeline(**kwargs):

        captured.update(kwargs)

        return sample_pipeline_result()

    monkeypatch.setattr(
        analysis_routes,
        "run_end_to_end_pipeline",
        fake_pipeline,
    )

    response = client.post(
        "/analysis/pipeline",
        json={
            "sample_size": 2,
            "random_state": 42,
            "force_rebuild": False,
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "completed"

    assert result["run_id"] == "run_test_123"

    assert result["reconstruction"]["canonical_matrix_match"] is True

    assert result["reconstruction"]["cache_hit"] is True

    assert result["report_generation"]["reports_generated"] == 1

    assert result["reports"][0]["status"] == "generated"

    assert result["reports"][0]["report"]["evidence_assessment"] == "insufficient"

    assert captured["sample_size"] == 2

    assert captured["random_state"] == 42

    assert captured["force_rebuild"] is False


def test_pipeline_endpoint_rejects_invalid_sample_size(client):

    response = client.post(
        "/analysis/pipeline",
        json={
            "sample_size": 0,
            "random_state": 42,
        },
    )

    assert response.status_code == 422


def test_pipeline_endpoint_handles_missing_artifacts(
    client,
    monkeypatch,
):

    def fake_pipeline(**kwargs):

        raise FileNotFoundError("Missing artifact")

    monkeypatch.setattr(
        analysis_routes,
        "run_end_to_end_pipeline",
        fake_pipeline,
    )

    response = client.post(
        "/analysis/pipeline",
        json={"sample_size": 2},
    )

    assert response.status_code == 503


def test_pipeline_endpoint_handles_internal_failure(
    client,
    monkeypatch,
    caplog,
):

    def fake_pipeline(**kwargs):

        raise RuntimeError("Simulated internal failure")

    monkeypatch.setattr(
        analysis_routes,
        "run_end_to_end_pipeline",
        fake_pipeline,
    )

    response = client.post(
        "/analysis/pipeline",
        json={"sample_size": 2},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Pipeline execution failed. Check API logs."
    )

    assert (
        "Complete TraceLens pipeline execution failed."
        in caplog.text
    )

    assert (
        "Simulated internal failure"
        not in response.json()["detail"]
    )