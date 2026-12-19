
import csv
from collections import Counter
from pathlib import Path


# Locate the dataset relative to this script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "HDFS_v1"
PREPROCESSED_DIR = DATA_DIR / "preprocessed"


def inspect_csv(filename):
    """Print CSV columns and count records without loading everything into memory."""

    path = PREPROCESSED_DIR / filename

    print(f"\n--- {filename} ---")

    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        print("Columns:", reader.fieldnames)

        count = 0
        for _ in reader:
            count += 1

    print("Total records:", count)


def inspect_ground_truth():
    """Load the official block-level normal/anomaly labels."""

    path = PREPROCESSED_DIR / "anomaly_label.csv"

    labels = {}
    counts = Counter()
    duplicates = 0

    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            block_id = row["BlockId"].strip()
            label = row["Label"].strip()

            if block_id in labels:
                duplicates += 1

            labels[block_id] = label
            counts[label] += 1

    print("\n--- GROUND TRUTH ---")
    print("Unique blocks:", len(labels))
    print("Label distribution:", dict(counts))
    print("Duplicate block IDs:", duplicates)

    return labels


def compare_event_trace_labels(ground_truth):
    """Cross-check Success/Fail against Normal/Anomaly."""

    path = PREPROCESSED_DIR / "Event_traces.csv"

    comparison = Counter()
    missing_blocks = 0
    total = 0

    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            block_id = row["BlockId"].strip()
            trace_label = row["Label"].strip()

            actual_label = ground_truth.get(block_id)

            if actual_label is None:
                missing_blocks += 1
                continue

            comparison[(actual_label, trace_label)] += 1
            total += 1

    print("\n--- LABEL CROSS-CHECK ---")
    print("Matched records:", total)
    print("Missing ground-truth blocks:", missing_blocks)

    for (actual, trace), count in sorted(comparison.items()):
        print(f"{actual} + {trace}: {count}")


def main():
    print("========== TRACELENS DATASET INSPECTION ==========")

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")

    print("\nDataset location:", DATA_DIR)

    ground_truth = inspect_ground_truth()

    inspect_csv("HDFS.log_templates.csv")
    inspect_csv("Event_occurrence_matrix.csv")
    inspect_csv("Event_traces.csv")

    compare_event_trace_labels(ground_truth)

    print("\n========== INSPECTION COMPLETE ==========")


if __name__ == "__main__":
    main()
