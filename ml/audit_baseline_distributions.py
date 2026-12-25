
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FEATURES_FILE = PROCESSED_DIR / "block_features.csv"
TRAIN_METADATA_FILE = PROCESSED_DIR / "train_metadata.csv"
X_TRAIN_FILE = PROCESSED_DIR / "X_train.csv"


def main():

    # Load the complete feature table and training metadata.
    full_data = pd.read_csv(
        FEATURES_FILE,
        dtype={
            "BlockId": "string",
            "anomaly_label": "string",
        },
    )

    train_metadata = pd.read_csv(
        TRAIN_METADATA_FILE,
        dtype={
            "BlockId": "string",
            "anomaly_label": "string",
        },
    )

    # Read the exact model input feature names.
    feature_columns = pd.read_csv(
        X_TRAIN_FILE,
        nrows=0,
    ).columns.tolist()

    # Validate metadata before joining.
    if train_metadata["BlockId"].isna().any():
        raise ValueError("Missing BlockIds in training metadata.")

    if train_metadata["BlockId"].duplicated().any():
        raise ValueError("Duplicate BlockIds in training metadata.")

    if full_data["BlockId"].duplicated().any():
        raise ValueError("Duplicate BlockIds in full feature table.")

    if not set(feature_columns).issubset(full_data.columns):
        raise ValueError("Some model features are missing.")

    if {"BlockId", "anomaly_label"} & set(feature_columns):
        raise ValueError("Identifier or target found in model inputs.")

    # Select training blocks using their identifiers.
    training_data = train_metadata.merge(
        full_data,
        on="BlockId",
        how="left",
        suffixes=("_split", "_full"),
        validate="one_to_one",
        sort=False,
    )

    if training_data["anomaly_label_full"].isna().any():
        raise ValueError("Some training blocks have no feature records.")

    # Confirm the split labels match the canonical labels.
    if not training_data["anomaly_label_split"].equals(
        training_data["anomaly_label_full"]
    ):
        raise ValueError("Training labels do not match canonical labels.")

    training_data = training_data.drop(
        columns=["anomaly_label_split"]
    ).rename(
        columns={"anomaly_label_full": "anomaly_label"}
    )

    # Separate normal and anomalous training blocks.
    normal = training_data.loc[
        training_data["anomaly_label"] == "Normal",
        feature_columns,
    ]

    anomaly = training_data.loc[
        training_data["anomaly_label"] == "Anomaly",
        feature_columns,
    ]

    if normal.empty or anomaly.empty:
        raise ValueError("Expected both training classes.")

    print("\n========== TRAINING DATA OVERVIEW ==========")

    print(f"Total training blocks: {len(training_data):,}")
    print(f"Normal training blocks: {len(normal):,}")
    print(f"Anomalous training blocks: {len(anomaly):,}")
    print(f"Numerical model features: {len(feature_columns)}")

    # Inspect distributions separately for both training classes.
    summary_rows = []

    for column in feature_columns:

        normal_values = normal[column]
        anomaly_values = anomaly[column]

        summary_rows.append({
            "feature": column,

            "normal_nonzero_%": round(
                normal_values.ne(0).mean() * 100, 3
            ),

            "normal_p95": normal_values.quantile(0.95),
            "normal_p99": normal_values.quantile(0.99),
            "normal_p99.5": normal_values.quantile(0.995),
            "normal_max": normal_values.max(),

            "anomaly_nonzero_%": round(
                anomaly_values.ne(0).mean() * 100, 3
            ),

            "anomaly_median": anomaly_values.median(),
            "anomaly_p95": anomaly_values.quantile(0.95),
            "anomaly_max": anomaly_values.max(),
        })

    summary = pd.DataFrame(summary_rows)

    print("\n========== TRAINING FEATURE DISTRIBUTIONS ==========")

    print(summary.round(3).to_string(index=False))

    print("\n========== NORMAL TRACE STATISTICS ==========")

    print(
        normal[
            ["trace_length", "unique_event_count"]
        ].describe().round(2).to_string()
    )

    print("\n========== ANOMALOUS TRACE STATISTICS ==========")

    print(
        anomaly[
            ["trace_length", "unique_event_count"]
        ].describe().round(2).to_string()
    )

    print("\nDistribution audit completed.")


if __name__ == "__main__":
    main()
