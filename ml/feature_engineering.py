
from pathlib import Path

import pandas as pd


# Event identifiers present in the HDFS dataset.
EVENT_COLUMNS = [f"E{i}" for i in range(1, 30)]

# Only these columns are allowed into our initial feature data.
FEATURE_SOURCE_COLUMNS = ["BlockId"] + EVENT_COLUMNS


def load_occurrence_matrix(
    matrix_path: str | Path,
) -> pd.DataFrame:
    """
    Load and validate the HDFS block-level event occurrence matrix.

    BlockId is retained as an identifier.
    Ground-truth labels and Type are deliberately excluded.
    """

    matrix_path = Path(matrix_path)

    if not matrix_path.is_file():
        raise FileNotFoundError(
            f"Occurrence matrix not found: {matrix_path}"
        )

    # Inspect the CSV header before loading its contents.
    available_columns = pd.read_csv(
        matrix_path,
        nrows=0,
    ).columns.tolist()

    missing_columns = [
        column
        for column in FEATURE_SOURCE_COLUMNS
        if column not in available_columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Load only BlockId and E1-E29.
    # Label and Type are never loaded.
    matrix = pd.read_csv(
        matrix_path,
        usecols=FEATURE_SOURCE_COLUMNS,
        dtype={"BlockId": "string"},
    )

    if matrix.empty:
        raise ValueError("Occurrence matrix contains no records.")

    # Every row must identify a valid block.
    if matrix["BlockId"].isna().any():
        raise ValueError("Missing BlockId values detected.")

    if matrix["BlockId"].str.strip().eq("").any():
        raise ValueError("Empty BlockId values detected.")

    if matrix["BlockId"].duplicated().any():
        raise ValueError("Duplicate BlockId values detected.")

    # Convert all event-count columns into numerical values.
    event_counts = matrix[EVENT_COLUMNS].apply(
        pd.to_numeric,
        errors="raise",
    )

    if event_counts.isna().any().any():
        raise ValueError("Missing event-count values detected.")

    if event_counts.isin(
        [float("inf"), float("-inf")]
    ).any().any():
        raise ValueError("Infinite event-count values detected.")

    if (event_counts < 0).any().any():
        raise ValueError("Negative event counts detected.")

    # Event frequencies must be whole numbers.
    if ((event_counts % 1) != 0).any().any():
        raise ValueError("Non-integer event counts detected.")

    matrix[EVENT_COLUMNS] = event_counts.astype("int64")

    return matrix

def build_block_features(
    matrix: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate numerical features for each HDFS block.

    Creates:
    - trace_length
    - unique_event_count
    - E1 through E29 event frequencies

    BlockId is retained only as an identifier.
    Ground-truth labels are not included.
    """

    required_columns = ["BlockId"] + EVENT_COLUMNS

    missing_columns = [
        column
        for column in required_columns
        if column not in matrix.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    event_counts = matrix[EVENT_COLUMNS]

    # Calculate the total number of events in each block.
    trace_length = event_counts.sum(axis=1)

    # Count how many event types occurred at least once.
    unique_event_count = event_counts.gt(0).sum(axis=1)

    # Start with the identifier and original event frequencies.
    features = matrix[required_columns].copy()

    # Insert the two derived numerical features.
    features.insert(1, "trace_length", trace_length)
    features.insert(2, "unique_event_count", unique_event_count)

    return features


def attach_canonical_labels(
    features: pd.DataFrame,
    labels_path: str | Path,
) -> pd.DataFrame:
    """
    Attach ground-truth labels from anomaly_label.csv.

    BlockId is used to join the two datasets.
    Only canonical Normal/Anomaly labels are accepted.
    """

    labels_path = Path(labels_path)

    if not labels_path.is_file():
        raise FileNotFoundError(
            f"Ground-truth file not found: {labels_path}"
        )

    if "BlockId" not in features.columns:
        raise ValueError("Features must contain BlockId.")

    if features["BlockId"].isna().any():
        raise ValueError("Feature data contains missing BlockIds.")

    if features["BlockId"].duplicated().any():
        raise ValueError("Feature data contains duplicate BlockIds.")

    # Read only the two canonical ground-truth columns.
    labels = pd.read_csv(
        labels_path,
        usecols=["BlockId", "Label"],
        dtype={
            "BlockId": "string",
            "Label": "string",
        },
    )

    if labels.empty:
        raise ValueError("Ground-truth file contains no records.")

    if labels.isna().any().any():
        raise ValueError("Ground-truth contains missing values.")

    if labels["BlockId"].str.strip().eq("").any():
        raise ValueError("Ground-truth contains empty BlockIds.")

    if labels["BlockId"].duplicated().any():
        raise ValueError("Duplicate BlockIds in ground-truth file.")

    allowed_labels = {"Normal", "Anomaly"}

    if not set(labels["Label"].unique()).issubset(allowed_labels):
        raise ValueError("Unexpected ground-truth label detected.")

    # Confirm that both datasets contain exactly the same blocks.
    feature_ids = set(features["BlockId"])
    label_ids = set(labels["BlockId"])

    missing_labels = feature_ids - label_ids
    extra_labels = label_ids - feature_ids

    if missing_labels or extra_labels:
        raise ValueError(
            f"BlockId mismatch: {len(missing_labels)} missing labels, "
            f"{len(extra_labels)} extra label records."
        )

    # Rename the target to distinguish it from other dataset labels.
    labels = labels.rename(
        columns={"Label": "anomaly_label"}
    )

    # Join labels without changing the feature row order.
    labelled_features = features.merge(
        labels,
        on="BlockId",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if len(labelled_features) != len(features):
        raise ValueError("Unexpected row count after label joining.")

    return labelled_features
