
import csv
from collections import Counter
from itertools import zip_longest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREPROCESSED_DIR = (
    PROJECT_ROOT / "data" / "raw" / "HDFS_v1" / "preprocessed"
)

MATRIX_FILE = PREPROCESSED_DIR / "Event_occurrence_matrix.csv"
TRACES_FILE = PREPROCESSED_DIR / "Event_traces.csv"

EVENT_COLUMNS = [f"E{i}" for i in range(1, 30)]


def parse_event_sequence(raw_features):
    """Convert [E5,E22,E5] into event occurrence counts."""

    sequence = raw_features.strip()

    if not sequence.startswith("[") or not sequence.endswith("]"):
        raise ValueError(f"Invalid event sequence: {sequence[:100]}")

    content = sequence[1:-1].strip()

    if not content:
        return Counter()

    events = [event.strip() for event in content.split(",")]

    unknown_events = set(events) - set(EVENT_COLUMNS)

    if unknown_events:
        raise ValueError(f"Unknown events: {unknown_events}")

    return Counter(events)


def compare_event_sequences():

    total_blocks = 0
    mismatched_blocks = 0
    mismatched_cells = 0
    sample_mismatches = []

    traces_with_empty_features = 0

    with (
        TRACES_FILE.open(
            "r", encoding="utf-8-sig", newline=""
        ) as trace_file,
        MATRIX_FILE.open(
            "r", encoding="utf-8-sig", newline=""
        ) as matrix_file,
    ):

        trace_reader = csv.DictReader(trace_file)
        matrix_reader = csv.DictReader(matrix_file)

        for trace_row, matrix_row in zip_longest(
            trace_reader, matrix_reader
        ):

            if trace_row is None or matrix_row is None:
                raise ValueError(
                    "The two files contain different numbers of rows."
                )

            trace_id = trace_row["BlockId"]
            matrix_id = matrix_row["BlockId"]

            if trace_id != matrix_id:
                raise ValueError(
                    f"Row order differs at row {total_blocks + 1}: "
                    f"{trace_id} != {matrix_id}. "
                    "Stopping to avoid comparing unrelated blocks."
                )

            event_counts = parse_event_sequence(
                trace_row["Features"]
            )

            if not event_counts:
                traces_with_empty_features += 1

            block_has_mismatch = False

            for event in EVENT_COLUMNS:

                sequence_count = event_counts.get(event, 0)
                matrix_count = int(matrix_row[event])

                if sequence_count != matrix_count:

                    mismatched_cells += 1
                    block_has_mismatch = True

                    if len(sample_mismatches) < 5:
                        sample_mismatches.append({
                            "BlockId": trace_id,
                            "Event": event,
                            "Sequence count": sequence_count,
                            "Matrix count": matrix_count,
                        })

            if block_has_mismatch:
                mismatched_blocks += 1

            total_blocks += 1

            if total_blocks % 100000 == 0:
                print(
                    f"Compared {total_blocks:,} blocks..."
                )

    print("\n========== SEQUENCE COMPARISON ==========")

    print(f"Blocks compared: {total_blocks:,}")
    print(f"Blocks with mismatches: {mismatched_blocks:,}")
    print(f"Mismatched event-count cells: {mismatched_cells:,}")
    print(f"Empty event sequences: {traces_with_empty_features:,}")

    print("\nSample mismatches:")

    if sample_mismatches:
        for mismatch in sample_mismatches:
            print(mismatch)
    else:
        print("None")

    print("\nComparison completed.")


if __name__ == "__main__":
    compare_event_sequences()
