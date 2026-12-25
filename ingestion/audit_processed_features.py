
from pathlib import Path

import pandas as pd

from ml.feature_engineering import (
    EVENT_COLUMNS,
    load_occurrence_matrix,
    build_block_features,
    attach_canonical_labels,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREPROCESSED_DIR = (
    PROJECT_ROOT / "data" / "raw" / "HDFS_v1" / "preprocessed"
)

MATRIX_FILE = PREPROCESSED_DIR / "Event_occurrence_matrix.csv"
LABEL_FILE = PREPROCESSED_DIR / "anomaly_label.csv"


def main():
    # Rebuild the labelled feature table from the verified sources.
    matrix = load_occurrence_matrix(MATRIX_FILE)

    features = build_block_features(matrix)

    data = attach_canonical_labels(
        features,
        LABEL_FILE,
    )

    feature_columns = [
        column
        for column in data.columns
        if column not in ["BlockId", "anomaly_label"]
    ]

    X = data[feature_columns]

    print("\n========== DATASET OVERVIEW ==========")

    print(f"Total blocks: {len(data):,}")
    print(f"Numerical features: {len(feature_columns)}")
    print(f"Total columns including metadata and target: {len(data.columns)}")

    print("\n========== DATA QUALITY ==========")

    print(
        "Missing values:",
        data.isna().sum().sum(),
    )

    print(
        "Duplicate BlockIds:",
        data["BlockId"].duplicated().sum(),
    )

    print(
        "Repeated numerical feature vectors:",
        X.duplicated().sum(),
    )

    # Investigate identical feature vectors with different labels.
    grouped_labels = data.groupby(
        feature_columns,
        sort=False,
    )["anomaly_label"]

    labels_per_vector = grouped_labels.nunique()
    blocks_per_vector = grouped_labels.size()

    mixed_vectors = labels_per_vector[
        labels_per_vector > 1
    ]

    print("\n========== FEATURE-LABEL COLLISIONS ==========")

    print(
        "Distinct numerical feature vectors:",
        len(labels_per_vector),
    )

    print(
        "Vectors appearing with both labels:",
        len(mixed_vectors),
    )

    print(
        "Blocks belonging to mixed-label vectors:",
        int(blocks_per_vector.loc[mixed_vectors.index].sum()),
    )
    # Count Normal and Anomaly blocks within each mixed feature pattern.
    label_counts_by_vector = (
        data.groupby(
            feature_columns + ["anomaly_label"],
            sort=False,
        )
        .size()
        .unstack(fill_value=0)
    )

    mixed_label_counts = label_counts_by_vector.loc[
        mixed_vectors.index,
        ["Normal", "Anomaly"],
    ]

    print("\nMixed-label pattern breakdown:")
    print(mixed_label_counts.to_string())

    # Minimum possible errors for one deterministic prediction per pattern.
    minority_error_floor = mixed_label_counts.min(axis=1).sum()

    print(
        "\nMinimum unavoidable classification errors "
        "on these observed patterns:",
        int(minority_error_floor),
    )

    print(
        "Percentage of complete dataset:",
        round(minority_error_floor / len(data) * 100, 4),
        "%",
    )
    
    print(
        "Vectors containing only one label:",
        int((labels_per_vector == 1).sum()),
    )

    print(
        "Blocks with identical feature patterns:",
        int(blocks_per_vector[blocks_per_vector > 1].sum()),
    )

    print(
        "Infinite numerical values:",
        X.isin([float("inf"), float("-inf")]).sum().sum(),
    )

    print(
        "Negative numerical values:",
        (X < 0).sum().sum(),
    )

    print(
        "Fractional numerical values:",
        ((X % 1) != 0).sum().sum(),
    )

    constant_features = [
        column
        for column in feature_columns
        if X[column].nunique() <= 1
    ]

    print("Constant features:", constant_features or "None")

    print("\n========== DERIVED FEATURE RANGES ==========")

    derived_summary = X[
        ["trace_length", "unique_event_count"]
    ].describe(
        percentiles=[0.50, 0.90, 0.95, 0.99]
    ).round(2)

    print(derived_summary.to_string())

    # Verify that derived features agree with original event counts.
    expected_trace_length = X[EVENT_COLUMNS].sum(axis=1)

    expected_unique_events = (
        X[EVENT_COLUMNS].gt(0).sum(axis=1)
    )

    trace_length_valid = (
        X["trace_length"].eq(expected_trace_length).all()
    )

    unique_events_valid = (
        X["unique_event_count"].eq(expected_unique_events).all()
    )

    print("\n========== FEATURE CONSISTENCY ==========")

    print("Trace length calculation valid:", trace_length_valid)
    print("Unique event calculation valid:", unique_events_valid)

    print("\n========== EVENT FREQUENCY RANGES ==========")

    event_summary = pd.DataFrame({
        "nonzero_blocks": (X[EVENT_COLUMNS] > 0).sum(),
        "zero_blocks": (X[EVENT_COLUMNS] == 0).sum(),
        "mean": X[EVENT_COLUMNS].mean(),
        "median": X[EVENT_COLUMNS].median(),
        "p95": X[EVENT_COLUMNS].quantile(0.95),
        "p99": X[EVENT_COLUMNS].quantile(0.99),
        "max": X[EVENT_COLUMNS].max(),
    }).round(2)

    print(event_summary.to_string())

    print("\n========== IQR OUTLIER REVIEW ==========")

    print(
        "IQR flags are statistical indicators, "
        "not automatically invalid records."
    )

    outlier_results = []

    for column in feature_columns:

        values = X[column]

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        low_count = (values < lower_bound).sum()
        high_count = (values > upper_bound).sum()

        outlier_results.append({
            "feature": column,
            "lower_bound": round(lower_bound, 2),
            "upper_bound": round(upper_bound, 2),
            "low_flags": int(low_count),
            "high_flags": int(high_count),
        })

    outlier_table = pd.DataFrame(outlier_results)

    print(outlier_table.to_string(index=False))

    print("\n========== CLASS BALANCE ==========")

    class_counts = data["anomaly_label"].value_counts()

    class_percentages = (
        data["anomaly_label"]
        .value_counts(normalize=True) * 100
    )

    print("Class counts:")
    print(class_counts.to_string())

    print("\nClass percentages:")
    print(class_percentages.round(2).to_string())

    if "Normal" in class_counts and "Anomaly" in class_counts:
        ratio = class_counts["Normal"] / class_counts["Anomaly"]

        print(f"\nNormal-to-Anomaly ratio: {ratio:.2f}:1")

    print("\nAudit completed.")


if __name__ == "__main__":
    main()
