import json

import pandas as pd
import pytest

from ingestion.log_feature_pipeline import (
    build_features_from_raw_log,
)
from ml.feature_engineering import EVENT_COLUMNS


MODEL_COLUMNS = (
    ["trace_length", "unique_event_count"]
    + [f"E{i}" for i in range(1, 22)]
    + [f"E{i}" for i in range(23, 30)]
)


def create_test_files(
    tmp_path,
    matrix_blocks=None,
    log_lines=None,
):

    if matrix_blocks is None:
        matrix_blocks = [
            ("blk_1", {"E1": 1, "E2": 1})
        ]

    if log_lines is None:
        log_lines = [
            (
                "081109 203000 1234 INFO DataNode: "
                "Receiving block blk_1 "
                "src: /10.0.0.1:1000 "
                "dest: /10.0.0.2:50010"
            ),
            (
                "081109 203001 1234 INFO DataNode: "
                "Verification succeeded for blk_1"
            ),
        ]

    templates_path = tmp_path / "templates.csv"
    matrix_path = tmp_path / "matrix.csv"
    log_path = tmp_path / "HDFS.log"
    config_path = tmp_path / "model_config.json"

    templates = pd.DataFrame({
        "EventId": ["E1", "E2"],
        "EventTemplate": [
            "[*]Receiving block[*]src:[*]dest:[*]",
            "[*]Verification succeeded for[*]",
        ],
    })

    templates.to_csv(
        templates_path,
        index=False,
    )

    rows = []

    for block_id, counts in matrix_blocks:

        row = {
            "BlockId": block_id,
            "Label": "Success",
            "Type": "",
        }

        row.update({
            event: 0
            for event in EVENT_COLUMNS
        })

        row.update(counts)

        rows.append(row)

    matrix = pd.DataFrame(rows)

    matrix.to_csv(
        matrix_path,
        index=False,
    )

    log_path.write_text(
        "\n".join(log_lines) + "\n",
        encoding="utf-8",
    )

    config_path.write_text(
        json.dumps({
            "feature_count": len(MODEL_COLUMNS),
            "feature_columns": MODEL_COLUMNS,
        }),
        encoding="utf-8",
    )

    return {
        "templates_path": templates_path,
        "matrix_path": matrix_path,
        "log_path": log_path,
        "config_path": config_path,
    }


def run_pipeline(files):

    return build_features_from_raw_log(
        log_path=files["log_path"],
        templates_path=files["templates_path"],
        matrix_path=files["matrix_path"],
        model_config_path=files["config_path"],
    )


def test_reconstructs_features_from_raw_log(tmp_path):

    files = create_test_files(tmp_path)

    features, audit = run_pipeline(files)

    assert len(features) == 1

    assert features.iloc[0]["BlockId"] == "blk_1"

    assert features.iloc[0]["trace_length"] == 2

    assert features.iloc[0]["unique_event_count"] == 2

    assert features.iloc[0]["E1"] == 1
    assert features.iloc[0]["E2"] == 1

    assert "E22" not in features.columns

    assert len(MODEL_COLUMNS) == 30

    assert audit["canonical_matrix_match"] is True

    assert audit["matched_lines"] == 2

    assert audit["event_cells_validated"] == 29


def test_rejects_unknown_block_id(tmp_path):

    logs = [
        (
            "081109 203000 1234 INFO DataNode: "
            "Receiving block blk_999 "
            "src: /10.0.0.1:1000 "
            "dest: /10.0.0.2:50010"
        )
    ]

    files = create_test_files(
        tmp_path,
        log_lines=logs,
    )

    with pytest.raises(
        ValueError,
        match="not found in canonical dataset",
    ):
        run_pipeline(files)


def test_rejects_malformed_log_line(tmp_path):

    files = create_test_files(
        tmp_path,
        log_lines=["This is not a valid HDFS log"],
    )

    with pytest.raises(
        ValueError,
        match="Malformed HDFS log",
    ):
        run_pipeline(files)


def test_rejects_multiple_block_ids_per_event(tmp_path):

    logs = [
        (
            "081109 203000 1234 INFO DataNode: "
            "Receiving block blk_1 "
            "src: /10.0.0.1:1000 "
            "dest: blk_2"
        )
    ]

    files = create_test_files(
        tmp_path,
        log_lines=logs,
    )

    with pytest.raises(
        ValueError,
        match="Expected exactly one BlockId",
    ):
        run_pipeline(files)


def test_detects_event_count_mismatch(tmp_path):

    files = create_test_files(
        tmp_path,
        matrix_blocks=[
            ("blk_1", {"E1": 2, "E2": 1})
        ],
    )

    with pytest.raises(
        ValueError,
        match="Raw-log reconstruction mismatch",
    ):
        run_pipeline(files)


def test_rejects_blocks_missing_from_raw_log(tmp_path):

    files = create_test_files(
        tmp_path,
        matrix_blocks=[
            ("blk_1", {"E1": 1, "E2": 1}),
            ("blk_2", {"E1": 1}),
        ],
    )

    with pytest.raises(
        ValueError,
        match="canonical blocks were not observed",
    ):
        run_pipeline(files)