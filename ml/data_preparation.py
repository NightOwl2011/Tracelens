
from math import ceil
from pathlib import Path

import pandas as pd

from ml.feature_engineering import (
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

TEST_SIZE = 0.20
RANDOM_SEED = 42

TARGET_COLUMN = "anomaly_label"
IDENTIFIER_COLUMN = "BlockId"

EXPECTED_LABELS = {"Normal", "Anomaly"}


def stratified_block_split(
    data: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split labelled HDFS blocks into training and testing datasets.

    Each BlockId belongs to exactly one partition.
    Stratification preserves the Normal/Anomaly proportions.
    """

    required_columns = [
        IDENTIFIER_COLUMN,
        TARGET_COLUMN,
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if data.empty:
        raise ValueError("Cannot split an empty dataset.")

    # Reset the index so every row has a unique position.
    data = data.reset_index(drop=True)

    if data[IDENTIFIER_COLUMN].isna().any():
        raise ValueError("Missing BlockIds detected.")

    if data[IDENTIFIER_COLUMN].duplicated().any():
        raise ValueError("Duplicate BlockIds detected.")

    if data[TARGET_COLUMN].isna().any():
        raise ValueError("Missing target labels detected.")

    observed_labels = set(data[TARGET_COLUMN].unique())

    if observed_labels != EXPECTED_LABELS:
        raise ValueError(
            f"Expected labels {EXPECTED_LABELS}, "
            f"but found {observed_labels}."
        )

    test_parts = []

    # Select test blocks independently from each class.
    for label in sorted(EXPECTED_LABELS):

        class_data = data.loc[
            data[TARGET_COLUMN] == label
        ]

        test_count = ceil(len(class_data) * test_size)

        if test_count >= len(class_data):
            raise ValueError(
                f"Not enough {label} records for this split."
            )

        selected_test = class_data.sample(
            n=test_count,
            random_state=random_state,
        )

        test_parts.append(selected_test)

    # Combine the selected test records.
    test_data = pd.concat(test_parts).sort_index()

    # All remaining blocks belong to the training set.
    train_data = data.drop(index=test_data.index)

    # Verify that no block appears in both datasets.
    train_ids = set(train_data[IDENTIFIER_COLUMN])
    test_ids = set(test_data[IDENTIFIER_COLUMN])

    if train_ids.intersection(test_ids):
        raise ValueError("BlockId leakage detected between splits.")

    if len(train_data) + len(test_data) != len(data):
        raise ValueError("Some records were lost during splitting.")

    return (
        train_data.reset_index(drop=True),
        test_data.reset_index(drop=True),
    )


def save_prepared_datasets(
    data: pd.DataFrame,
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    output_dir: str | Path = PROJECT_ROOT / "data" / "processed",
) -> tuple[list[str], list[str]]:
    """
    Save the complete labelled dataset and leakage-safe ML splits.

    Constant features are identified using training data only.
    BlockId and anomaly_label are stored separately from X.
    """

    output_dir = Path(output_dir)

    identifier_columns = ["BlockId", "anomaly_label"]

    expected_columns = list(data.columns)

    for name, partition in [
        ("training", train_data),
        ("testing", test_data),
    ]:
        if list(partition.columns) != expected_columns:
            raise ValueError(
                f"{name} columns do not match the complete dataset."
            )

        if partition["BlockId"].isna().any():
            raise ValueError(f"Missing BlockIds in {name} data.")

        if partition["BlockId"].duplicated().any():
            raise ValueError(f"Duplicate BlockIds in {name} data.")

    # Ensure the partitions contain distinct blocks.
    if set(train_data["BlockId"]) & set(test_data["BlockId"]):
        raise ValueError("BlockId overlap detected.")

    # Identify numerical feature columns.
    feature_columns = [
        column
        for column in data.columns
        if column not in identifier_columns
    ]

    # Fit constant-feature selection using training data only.
    constant_features = [
        column
        for column in feature_columns
        if train_data[column].nunique(dropna=False) <= 1
    ]

    model_feature_columns = [
        column
        for column in feature_columns
        if column not in constant_features
    ]

    if not model_feature_columns:
        raise ValueError("No usable model features remain.")

    # Create the output directory if it does not exist.
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the complete labelled feature table.
    data.to_csv(
        output_dir / "block_features.csv",
        index=False,
    )

    # Save training inputs without identifiers or targets.
    train_data[model_feature_columns].to_csv(
        output_dir / "X_train.csv",
        index=False,
    )

    # Save testing inputs without identifiers or targets.
    test_data[model_feature_columns].to_csv(
        output_dir / "X_test.csv",
        index=False,
    )

    # Save identifiers and ground-truth targets separately.
    train_data[identifier_columns].to_csv(
        output_dir / "train_metadata.csv",
        index=False,
    )

    test_data[identifier_columns].to_csv(
        output_dir / "test_metadata.csv",
        index=False,
    )

    return model_feature_columns, constant_features


def main():
    # Reconstruct the complete labelled dataset.
    matrix = load_occurrence_matrix(MATRIX_FILE)

    features = build_block_features(matrix)

    labelled_data = attach_canonical_labels(
        features,
        LABEL_FILE,
    )

    # Perform the reproducible stratified split.
    train_data, test_data = stratified_block_split(
        labelled_data
    )

    print("\n========== TRAIN/TEST SPLIT ==========")

    print(f"Random seed: {RANDOM_SEED}")
    print(f"Test size: {TEST_SIZE:.0%}")

    print(f"\nTraining records: {len(train_data):,}")
    print(f"Testing records: {len(test_data):,}")

    print("\nTraining label distribution:")
    print(train_data[TARGET_COLUMN].value_counts())

    print("\nTesting label distribution:")
    print(test_data[TARGET_COLUMN].value_counts())

    print("\nTraining class percentages:")
    print(
        (
            train_data[TARGET_COLUMN]
            .value_counts(normalize=True) * 100
        ).round(2)
    )

    print("\nTesting class percentages:")
    print(
        (
            test_data[TARGET_COLUMN]
            .value_counts(normalize=True) * 100
        ).round(2)
    )

    train_ids = set(train_data[IDENTIFIER_COLUMN])
    test_ids = set(test_data[IDENTIFIER_COLUMN])

    print("\n========== LEAKAGE CHECK ==========")

    print("Overlapping BlockIds:", len(train_ids & test_ids))

    print(
        "All blocks accounted for:",
        len(train_data) + len(test_data) == len(labelled_data),
    )

    print(
        "Training and testing disjoint:",
        train_ids.isdisjoint(test_ids),
    )
        # Save the processed dataset and model-ready partitions.
    model_features, excluded_features = save_prepared_datasets(
        labelled_data,
        train_data,
        test_data,
    )

    print("\n========== SAVED DATASETS ==========")

    print("Output directory: data/processed/")
    print("Model input features:", len(model_features))
    print("Excluded constant features:", excluded_features)

    print("\nModel feature files:")
    print("X_train.csv:", len(train_data), "rows")
    print("X_test.csv:", len(test_data), "rows")

    print("\nMetadata files:")
    print("train_metadata.csv and test_metadata.csv")

if __name__ == "__main__":
    main()
