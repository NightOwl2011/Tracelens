import json

import pandas as pd
import pytest

import api.services.pipeline as pipeline


MODEL_COLUMNS = (
    ["trace_length", "unique_event_count"]
    + [f"E{i}" for i in range(1, 22)]
    + [f"E{i}" for i in range(23, 30)]
)


def create_feature_frame():

    data = {
        column: [2, 3]
        for column in MODEL_COLUMNS
    }

    frame = pd.DataFrame(data)

    frame.insert(
        0,
        "BlockId",
        ["blk_1", "blk_2"],
    )

    return frame


def configure_cache_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "PROCESSED_DIR", tmp_path)
    log_path = tmp_path / "HDFS.log"
    template_path = tmp_path / "templates.csv"
    matrix_path = tmp_path / "matrix.csv"
    config_path = tmp_path / "model_config.json"

    log_path.write_text("test log", encoding="utf-8")
    template_path.write_text("test templates", encoding="utf-8")
    matrix_path.write_text("test matrix", encoding="utf-8")

    config_path.write_text(
        json.dumps({
            "feature_count": len(MODEL_COLUMNS),
            "feature_columns": MODEL_COLUMNS,
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(pipeline, "DEFAULT_LOG_PATH", log_path)
    monkeypatch.setattr(pipeline, "DEFAULT_TEMPLATE_PATH", template_path)
    monkeypatch.setattr(pipeline, "DEFAULT_MATRIX_PATH", matrix_path)
    monkeypatch.setattr(pipeline, "DEFAULT_MODEL_CONFIG_PATH", config_path)

    monkeypatch.setattr(
        pipeline,
        "RAW_FEATURE_CACHE_PATH",
        tmp_path / "features.joblib",
    )

    monkeypatch.setattr(
        pipeline,
        "RAW_FEATURE_MANIFEST_PATH",
        tmp_path / "manifest.json",
    )


def test_builds_cache_and_reuses_it(tmp_path, monkeypatch):

    configure_cache_environment(tmp_path, monkeypatch)

    features = create_feature_frame()

    audit = {
        "blocks_reconstructed": 2,
        "model_feature_count": 30,
        "canonical_matrix_match": True,
    }

    calls = {"count": 0}

    def fake_builder(**kwargs):

        calls["count"] += 1

        return features.copy(), audit.copy()

    monkeypatch.setattr(
        pipeline,
        "build_features_from_raw_log",
        fake_builder,
    )

    first_features, first_audit, first_cache_hit = (
        pipeline.load_or_build_raw_features()
    )

    second_features, second_audit, second_cache_hit = (
        pipeline.load_or_build_raw_features()
    )

    assert calls["count"] == 1

    assert first_cache_hit is False
    assert second_cache_hit is True

    pd.testing.assert_frame_equal(
        first_features,
        second_features,
    )

    assert first_audit == second_audit

    assert pipeline.RAW_FEATURE_CACHE_PATH.exists()
    assert pipeline.RAW_FEATURE_MANIFEST_PATH.exists()


def test_runs_detection_and_report_generation(monkeypatch):

    features = create_feature_frame()

    audit = {
        "blocks_reconstructed": 2,
        "model_feature_count": 30,
        "canonical_matrix_match": True,
    }

    monkeypatch.setattr(
        pipeline,
        "load_or_build_raw_features",
        lambda **kwargs: (features, audit, True),
    )

    captured = {}

    def fake_execute_analysis(**kwargs):

        captured.update(kwargs)

        return {
            "run_id": "run_test_123",
            "dataset_id": "hdfs_raw_full",
            "created_at": "2027-01-01T00:00:00+00:00",
            "dataset_source": "LogHub HDFS_v1",
            "summary": {
                "records_processed": 2,
                "incidents_created": 2,
            },
        }

    monkeypatch.setattr(
        pipeline,
        "execute_analysis",
        fake_execute_analysis,
    )

    fake_reports = [
        {
            "incident_id": "incident_1",
            "status": "generated",
            "report": {"summary": "Test report 1"},
        },
        {
            "incident_id": "incident_2",
            "status": "failed",
            "error_message": "Mocked failure",
        },
    ]

    report_calls = []

    def fake_report_generation(**kwargs):

        report_calls.append(kwargs)

        return fake_reports

    monkeypatch.setattr(
        pipeline,
        "generate_reports_for_run_from_environment",
        fake_report_generation,
    )

    result = pipeline.run_end_to_end_pipeline(
        sample_size=2,
        random_state=42,
    )

    assert captured["dataset_id"] == "hdfs_raw_full"

    assert captured["feature_data"].equals(features)

    assert captured["split_name"] == "raw_log_inference"

    assert captured["sample_size"] == 2

    assert len(report_calls) == 1

    assert report_calls[0]["run_id"] == "run_test_123"

    assert result["run_id"] == "run_test_123"

    assert result["reconstruction"]["cache_hit"] is True

    assert result["report_generation"]["reports_generated"] == 1

    assert result["report_generation"]["reports_failed"] == 1

    assert result["report_generation"]["status"] == "completed_with_failures"


def test_skips_report_generation_when_no_incidents(
    monkeypatch,
):

    features = create_feature_frame()

    audit = {
        "blocks_reconstructed": 2,
        "model_feature_count": 30,
        "canonical_matrix_match": True,
    }

    monkeypatch.setattr(
        pipeline,
        "load_or_build_raw_features",
        lambda **kwargs: (features, audit, True),
    )

    monkeypatch.setattr(
        pipeline,
        "execute_analysis",
        lambda **kwargs: {
            "run_id": "run_no_incidents",
            "summary": {
                "records_processed": 2,
                "incidents_created": 0,
            },
        },
    )

    def unexpected_report_generation(**kwargs):

        pytest.fail(
            "LLM report generation should not run without incidents."
        )

    monkeypatch.setattr(
        pipeline,
        "generate_reports_for_run_from_environment",
        unexpected_report_generation,
    )

    result = pipeline.run_end_to_end_pipeline(
        sample_size=2,
    )

    assert result["reports"] == []

    assert (
        result["report_generation"]["status"]
        == "skipped_no_incidents"
    )

    assert result["report_generation"]["reports_generated"] == 0