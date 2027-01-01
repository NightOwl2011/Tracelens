import json
from pathlib import Path

import numpy as np
import pandas as pd

from ingestion.log_parser import HDFSLogParser
from ingestion.event_template_matcher import EventTemplateMatcher

from ml.feature_engineering import (
    EVENT_COLUMNS,
    build_block_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_LOG_PATH = (
    PROJECT_ROOT / "data/raw/HDFS_v1/HDFS.log"
)

DEFAULT_TEMPLATE_PATH = (
    PROJECT_ROOT
    / "data/raw/HDFS_v1/preprocessed/HDFS.log_templates.csv"
)

DEFAULT_MATRIX_PATH = (
    PROJECT_ROOT
    / "data/raw/HDFS_v1/preprocessed/Event_occurrence_matrix.csv"
)

DEFAULT_MODEL_CONFIG_PATH = (
    PROJECT_ROOT / "artifacts/isolation_forest_config.json"
)


def load_block_registry(
    matrix_path: str | Path,
) -> tuple[list[str], dict[str, int]]:
    """
    Load canonical BlockIds only.

    No event counts, labels or Type values are loaded here.
    """

    matrix_path = Path(matrix_path)

    if not matrix_path.is_file():
        raise FileNotFoundError(matrix_path)

    block_data = pd.read_csv(
        matrix_path,
        usecols=["BlockId"],
        dtype={"BlockId": "string"},
    )

    if block_data.empty:
        raise ValueError("Canonical BlockId registry is empty.")

    if block_data["BlockId"].isna().any():
        raise ValueError("Missing canonical BlockIds.")

    block_ids = block_data["BlockId"].tolist()

    if len(block_ids) != len(set(block_ids)):
        raise ValueError("Duplicate canonical BlockIds.")

    block_index = {
        block_id: index
        for index, block_id in enumerate(block_ids)
    }

    return block_ids, block_index


def validate_against_occurrence_matrix(
    reconstructed_counts: np.ndarray,
    block_ids: list[str],
    block_index: dict[str, int],
    matrix_path: str | Path,
    chunk_size: int = 50000,
) -> dict:
    """
    Compare reconstructed event counts against the
    canonical Event_occurrence_matrix.csv.

    The canonical matrix is read in chunks to control memory.

    Every BlockId and every event count must match exactly.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    matrix_path = Path(matrix_path)

    available_columns = pd.read_csv(
        matrix_path,
        nrows=0,
    ).columns.tolist()

    required_columns = ["BlockId"] + EVENT_COLUMNS

    missing_columns = [
        column
        for column in required_columns
        if column not in available_columns
    ]

    if missing_columns:
        raise ValueError(
            f"Canonical matrix is missing columns: {missing_columns}"
        )

    seen = np.zeros(len(block_ids), dtype=bool)

    matrix_rows = 0
    matched_blocks = 0

    reader = pd.read_csv(
        matrix_path,
        usecols=required_columns,
        dtype={"BlockId": "string"},
        chunksize=chunk_size,
    )

    for chunk in reader:

        if chunk["BlockId"].isna().any():
            raise ValueError(
                "Canonical matrix contains missing BlockIds."
            )

        try:
            indices = np.array(
                [
                    block_index[block_id]
                    for block_id in chunk["BlockId"].tolist()
                ],
                dtype=np.int64,
            )

        except KeyError as exc:
            raise ValueError(
                f"Unknown BlockId in canonical matrix: {exc}"
            ) from exc

        if len(np.unique(indices)) != len(indices):
            raise ValueError(
                "Duplicate BlockIds detected in canonical matrix."
            )

        if seen[indices].any():
            raise ValueError(
                "Duplicate BlockIds detected across matrix chunks."
            )

        seen[indices] = True

        numeric_values = chunk[EVENT_COLUMNS].apply(
            pd.to_numeric,
            errors="raise",
        )

        values = numeric_values.to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError(
                "Non-finite event counts in canonical matrix."
            )

        if (values < 0).any():
            raise ValueError(
                "Negative event counts in canonical matrix."
            )

        if ((values % 1) != 0).any():
            raise ValueError(
                "Fractional event counts in canonical matrix."
            )

        expected_counts = values.astype(np.int64)

        actual_counts = reconstructed_counts[indices]

        differences = expected_counts != actual_counts

        if differences.any():

            row_index, column_index = np.argwhere(
                differences
            )[0]

            block_id = chunk.iloc[row_index]["BlockId"]
            event_id = EVENT_COLUMNS[column_index]

            raise ValueError(
                "Raw-log reconstruction mismatch: "
                f"BlockId={block_id}, "
                f"EventId={event_id}, "
                f"expected={expected_counts[row_index, column_index]}, "
                f"actual={actual_counts[row_index, column_index]}"
            )

        matrix_rows += len(chunk)
        matched_blocks += len(chunk)

    if matrix_rows != len(block_ids):
        raise ValueError(
            "Canonical matrix row count does not match "
            f"the BlockId registry: {matrix_rows} vs {len(block_ids)}."
        )

    if not seen.all():
        raise ValueError(
            "Some canonical BlockIds were not validated."
        )

    return {
        "matrix_rows": matrix_rows,
        "matched_blocks": matched_blocks,
        "event_cells_validated": (
            matched_blocks * len(EVENT_COLUMNS)
        ),
    }


def load_model_feature_columns(
    config_path: str | Path,
) -> list[str]:
    """
    Load the authoritative ordered feature schema
    from the saved Isolation Forest configuration.
    """

    config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    feature_columns = config.get("feature_columns")

    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError(
            "Invalid feature_columns in model configuration."
        )

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Duplicate model feature columns.")

    if "BlockId" in feature_columns:
        raise ValueError("BlockId cannot be a model input.")

    if "anomaly_label" in feature_columns:
        raise ValueError("Ground-truth labels cannot be model inputs.")

    if config.get("feature_count") != len(feature_columns):
        raise ValueError(
            "Model feature_count does not match feature_columns."
        )

    return feature_columns


def build_features_from_raw_log(
    log_path: str | Path = DEFAULT_LOG_PATH,
    templates_path: str | Path = DEFAULT_TEMPLATE_PATH,
    matrix_path: str | Path = DEFAULT_MATRIX_PATH,
    model_config_path: str | Path = DEFAULT_MODEL_CONFIG_PATH,
) -> tuple[pd.DataFrame, dict]:
    """
    Reconstruct complete HDFS block-level features
    directly from the original raw HDFS log.

    Strictly validates:
    - log parsing
    - event-template matching
    - one BlockId per event
    - canonical BlockId membership
    - complete block coverage
    - exact event-count equality with the canonical matrix
    - model feature names and ordering

    Returns:
        model_features: BlockId + ordered model features
        audit: reconstruction and validation statistics
    """

    log_path = Path(log_path)

    if not log_path.is_file():
        raise FileNotFoundError(log_path)

    # ----------------------------------------
    # 1. Load canonical BlockId registry
    # ----------------------------------------

    block_ids, block_index = load_block_registry(
        matrix_path
    )

    # Fixed-size numerical storage.
    # int64 safely stores event frequencies.
    event_counts = np.zeros(
        (len(block_ids), len(EVENT_COLUMNS)),
        dtype=np.int64,
    )

    event_index = {
        event_id: index
        for index, event_id in enumerate(EVENT_COLUMNS)
    }

    # ----------------------------------------
    # 2. Initialise parser and event matcher
    # ----------------------------------------

    parser = HDFSLogParser()

    matcher = EventTemplateMatcher(
        templates_path
    )

    audit = {
        "lines_processed": 0,
        "valid_lines": 0,
        "matched_lines": 0,
        "events_counted": 0,
        "blocks_reconstructed": 0,
        "canonical_matrix_match": False,
    }

    observed_blocks = np.zeros(
        len(block_ids),
        dtype=bool,
    )

    # ----------------------------------------
    # 3. Stream and aggregate raw HDFS logs
    # ----------------------------------------

    for entry, issue in parser.iter_file(log_path):

        audit["lines_processed"] += 1

        if issue is not None:
            raise ValueError(
                f"Malformed HDFS log at line "
                f"{issue.line_number}: {issue.reason}"
            )

        audit["valid_lines"] += 1

        event_id = matcher.match(entry.message)

        if event_id is None:
            raise ValueError(
                f"No event template matched line "
                f"{entry.line_number}: {entry.message[:150]}"
            )

        if len(entry.block_ids) != 1:
            raise ValueError(
                f"Expected exactly one BlockId at line "
                f"{entry.line_number}; found {entry.block_ids}."
            )

        block_id = entry.block_ids[0]

        if block_id not in block_index:
            raise ValueError(
                f"BlockId not found in canonical dataset: {block_id}"
            )

        row_index = block_index[block_id]
        column_index = event_index[event_id]

        event_counts[row_index, column_index] += 1

        observed_blocks[row_index] = True

        audit["matched_lines"] += 1
        audit["events_counted"] += 1

    # ----------------------------------------
    # 4. Check complete block coverage
    # ----------------------------------------

    missing_indices = np.flatnonzero(
        ~observed_blocks
    )

    if len(missing_indices):

        missing_examples = [
            block_ids[index]
            for index in missing_indices[:10]
        ]

        raise ValueError(
            f"{len(missing_indices)} canonical blocks "
            f"were not observed in the raw log. "
            f"Examples: {missing_examples}"
        )

    audit["blocks_reconstructed"] = len(block_ids)

    # ----------------------------------------
    # 5. Validate against canonical matrix
    # ----------------------------------------

    matrix_audit = validate_against_occurrence_matrix(
        reconstructed_counts=event_counts,
        block_ids=block_ids,
        block_index=block_index,
        matrix_path=matrix_path,
    )

    audit["canonical_matrix_match"] = True
    audit.update(matrix_audit)

    # ----------------------------------------
    # 6. Build numerical block features
    # ----------------------------------------

    event_matrix = pd.DataFrame(
        event_counts,
        columns=EVENT_COLUMNS,
    )

    event_matrix.insert(
        0,
        "BlockId",
        block_ids,
    )

    complete_features = build_block_features(
        event_matrix
    )

    # ----------------------------------------
    # 7. Apply exact saved model feature schema
    # ----------------------------------------

    model_columns = load_model_feature_columns(
        model_config_path
    )

    missing_features = [
        column
        for column in model_columns
        if column not in complete_features.columns
    ]

    if missing_features:
        raise ValueError(
            f"Model features missing from reconstructed data: "
            f"{missing_features}"
        )

    model_features = complete_features[
        ["BlockId"] + model_columns
    ].copy()

    if model_features.empty:
        raise ValueError("No reconstructed features available.")

    numeric_features = model_features[model_columns]

    if numeric_features.isna().any().any():
        raise ValueError("Missing reconstructed feature values.")

    if not np.isfinite(
        numeric_features.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite reconstructed feature values."
        )

    audit["model_feature_count"] = len(model_columns)
    audit["model_feature_columns"] = model_columns

    return model_features, audit