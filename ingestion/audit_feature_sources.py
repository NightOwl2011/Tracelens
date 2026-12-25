
import csv
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREPROCESSED_DIR = (
    PROJECT_ROOT / "data" / "raw" / "HDFS_v1" / "preprocessed"
)

MATRIX_FILE = PREPROCESSED_DIR / "Event_occurrence_matrix.csv"
LABEL_FILE = PREPROCESSED_DIR / "anomaly_label.csv"

EVENT_COLUMNS = [f"E{i}" for i in range(1, 30)]

LABEL_MAPPING = {
    "Normal": "Success",
    "Anomaly": "Fail",
}


def load_ground_truth():
    """Load canonical block-level labels."""

    labels = {}
    duplicate_ids = 0

    with LABEL_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            block_id = row["BlockId"]
            label = row["Label"]

            if block_id in labels:
                duplicate_ids += 1

            labels[block_id] = label

    return labels, duplicate_ids


def audit_occurrence_matrix():
    """Validate matrix structure, values and canonical labels."""

    ground_truth, duplicate_gt = load_ground_truth()

    block_ids = set()

    row_count = 0
    duplicate_blocks = 0
    missing_ground_truth = 0
    label_mismatches = 0
    unexpected_labels = 0

    matrix_labels = Counter()
    type_values = Counter()

    invalid_feature_cells = 0
    negative_feature_values = 0

    minimum_feature_value = None
    maximum_feature_value = None

    with MATRIX_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        reader = csv.DictReader(file)

        required_columns = (
            ["BlockId", "Label", "Type"] + EVENT_COLUMNS
        )

        missing_columns = [
            column for column in required_columns
            if column not in (reader.fieldnames or [])
        ]

        if missing_columns:
            raise ValueError(
                f"Missing matrix columns: {missing_columns}"
            )

        for row in reader:
            row_count += 1

            block_id = row["BlockId"]

            if block_id in block_ids:
                duplicate_blocks += 1

            block_ids.add(block_id)

            matrix_label = row["Label"]
            matrix_labels[matrix_label] += 1

            type_values[row["Type"].strip() or "<blank>"] += 1

            canonical_label = ground_truth.get(block_id)

            if canonical_label is None:
                missing_ground_truth += 1

            elif LABEL_MAPPING.get(canonical_label) != matrix_label:
                label_mismatches += 1

            if matrix_label not in LABEL_MAPPING.values():
                unexpected_labels += 1

            for column in EVENT_COLUMNS:
                raw_value = row[column].strip()

                try:
                    value = int(raw_value)

                except ValueError:
                    invalid_feature_cells += 1
                    continue

                if value < 0:
                    negative_feature_values += 1

                if minimum_feature_value is None:
                    minimum_feature_value = value

                minimum_feature_value = min(
                    minimum_feature_value, value
                )

                maximum_feature_value = (
                    value if maximum_feature_value is None
                    else max(maximum_feature_value, value)
                )

    print("\n========== FEATURE SOURCE AUDIT ==========")

    print(f"Matrix records: {row_count:,}")
    print(f"Unique BlockIds: {len(block_ids):,}")
    print(f"Duplicate BlockIds: {duplicate_blocks:,}")

    print("\n========== GROUND TRUTH ==========")

    print(f"Canonical labels: {len(ground_truth):,}")
    print(f"Duplicate canonical IDs: {duplicate_gt:,}")
    print(f"Missing ground-truth matches: {missing_ground_truth:,}")
    print(f"Label mismatches: {label_mismatches:,}")
    print(f"Unexpected matrix labels: {unexpected_labels:,}")

    print("\nMatrix label distribution:")
    for label, count in sorted(matrix_labels.items()):
        print(f"  {label}: {count:,}")

    print("\n========== FEATURE VALIDATION ==========")

    print(f"Event columns: {len(EVENT_COLUMNS)}")
    print(f"Invalid numerical cells: {invalid_feature_cells:,}")
    print(f"Negative feature values: {negative_feature_values:,}")
    print(f"Minimum event count: {minimum_feature_value}")
    print(f"Maximum event count: {maximum_feature_value}")

    print("\n========== TYPE COLUMN ==========")

    for value, count in type_values.most_common():
        print(f"  {value}: {count:,}")

    print("\nAudit completed.")


if __name__ == "__main__":
    audit_occurrence_matrix()
