
import pandas as pd
import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.routes.datasets as datasets_route


@pytest.fixture
def dataset_environment(tmp_path, monkeypatch):

    train_file = tmp_path / "X_train.csv"
    test_file = tmp_path / "X_test.csv"
    metadata_file = tmp_path / "test_metadata.csv"

    features = pd.DataFrame({
        "trace_length": [10, 20],
        "unique_event_count": [3, 4],
    })

    features.to_csv(train_file, index=False)
    features.to_csv(test_file, index=False)

    pd.DataFrame({
        "BlockId": ["blk_1", "blk_2"]
    }).to_csv(metadata_file, index=False)

    monkeypatch.setattr(
        datasets_route, "X_TRAIN_FILE", train_file
    )
    monkeypatch.setattr(
        datasets_route, "X_TEST_FILE", test_file
    )
    monkeypatch.setattr(
        datasets_route, "TEST_METADATA_FILE", metadata_file
    )

    saved_records = []

    monkeypatch.setattr(
        datasets_route,
        "register_dataset",
        lambda record: saved_records.append(record),
    )

    app = FastAPI()
    app.include_router(datasets_route.router)

    return {
        "client": TestClient(app),
        "train": train_file,
        "test": test_file,
        "metadata": metadata_file,
        "saved": saved_records,
    }


def test_valid_dataset_selection(dataset_environment):

    client = dataset_environment["client"]

    response = client.post(
        "/datasets/select",
        json={
            "dataset_id": "hdfs_test",
            "sample_size": 2,
            "random_state": 42,
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "selected"
    assert result["total_records"] == 2
    assert result["selected_records"] == 2
    assert result["feature_count"] == 2

    assert len(dataset_environment["saved"]) == 1


def test_rejects_empty_test_dataset(dataset_environment):

    dataset_environment["test"].write_text(
        "",
        encoding="utf-8",
    )

    response = dataset_environment["client"].post(
        "/datasets/select",
        json={"sample_size": 1},
    )

    assert response.status_code == 500
    assert "empty" in response.json()["detail"].lower()


def test_rejects_missing_block_id_field(dataset_environment):

    pd.DataFrame({
        "WrongColumn": ["blk_1", "blk_2"]
    }).to_csv(
        dataset_environment["metadata"],
        index=False,
    )

    response = dataset_environment["client"].post(
        "/datasets/select",
        json={"sample_size": 1},
    )

    assert response.status_code == 500
    assert "BlockId" in response.json()["detail"]


def test_rejects_empty_test_records(dataset_environment):

    pd.DataFrame(
        columns=["trace_length", "unique_event_count"]
    ).to_csv(
        dataset_environment["test"],
        index=False,
    )

    response = dataset_environment["client"].post(
        "/datasets/select",
        json={"sample_size": 1},
    )

    assert response.status_code == 500
    assert "no records" in response.json()["detail"]


def test_rejects_missing_feature_column(dataset_environment):

    pd.DataFrame({
        "trace_length": [10, 20],
    }).to_csv(
        dataset_environment["test"],
        index=False,
    )

    response = dataset_environment["client"].post(
        "/datasets/select",
        json={"sample_size": 1},
    )

    assert response.status_code == 500
    assert "schemas differ" in response.json()["detail"]


def test_rejects_blank_block_id(dataset_environment):

    pd.DataFrame({
        "BlockId": ["blk_1", "  "]
    }).to_csv(
        dataset_environment["metadata"],
        index=False,
    )

    response = dataset_environment["client"].post(
        "/datasets/select",
        json={"sample_size": 1},
    )

    assert response.status_code == 500
    assert "empty BlockIds" in response.json()["detail"]


def test_rejects_missing_dataset_file(dataset_environment):

    dataset_environment["test"].unlink()

    response = dataset_environment["client"].post(
        "/datasets/select",
        json={"sample_size": 1},
    )

    assert response.status_code == 503


def test_rejects_sample_larger_than_dataset(dataset_environment):

    response = dataset_environment["client"].post(
        "/datasets/select",
        json={"sample_size": 3},
    )

    assert response.status_code == 422
    assert "exceeds available records" in response.json()["detail"]
def test_dataset_persistence_failure_is_logged(
    dataset_environment,
    monkeypatch,
    caplog,
):

    def fail_registration(record):
        raise RuntimeError("Simulated database failure")

    monkeypatch.setattr(
        datasets_route,
        "register_dataset",
        fail_registration,
    )

    response = dataset_environment["client"].post(
        "/datasets/select",
        json={"sample_size": 1},
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Unable to persist dataset metadata."
    )

    assert (
        "Unable to persist selected dataset metadata."
        in caplog.text
    )

    assert (
        "Simulated database failure"
        not in response.json()["detail"]
    )