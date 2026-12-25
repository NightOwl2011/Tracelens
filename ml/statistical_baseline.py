import json

from pathlib import Path

import pandas as pd

from ml.feature_engineering import EVENT_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FEATURES_FILE = PROCESSED_DIR / "block_features.csv"
TRAIN_METADATA_FILE = PROCESSED_DIR / "train_metadata.csv"

UPPER_TAIL_QUANTILE = 0.995

X_TEST_FILE = PROCESSED_DIR / "X_test.csv"
TEST_METADATA_FILE = PROCESSED_DIR / "test_metadata.csv"

def load_training_data() -> pd.DataFrame:
    """
    Load only training blocks and verify their canonical labels.
    The test partition is never accessed.
    """

    full_data = pd.read_csv(
        FEATURES_FILE,
        dtype={
            "BlockId": "string",
            "anomaly_label": "string",
        },
    )

    metadata = pd.read_csv(
        TRAIN_METADATA_FILE,
        dtype={
            "BlockId": "string",
            "anomaly_label": "string",
        },
    )

    training = metadata.merge(
        full_data,
        on="BlockId",
        how="left",
        suffixes=("_split", "_source"),
        validate="one_to_one",
        sort=False,
    )

    if len(training) != len(metadata):
        raise ValueError("Training records were lost during joining.")

    if training["anomaly_label_source"].isna().any():
        raise ValueError("Some training blocks have no feature records.")

    if not training["anomaly_label_split"].equals(
        training["anomaly_label_source"]
    ):
        raise ValueError("Training labels do not match canonical labels.")

    training = training.drop(
        columns=["anomaly_label_split"]
    ).rename(
        columns={"anomaly_label_source": "anomaly_label"}
    )

    return training


def derive_normal_profile(
    training_data: pd.DataFrame,
) -> dict:
    """
    Derive anomaly-detection thresholds from Normal training blocks only.
    """

    normal = training_data.loc[
        training_data["anomaly_label"] == "Normal"
    ]

    if normal.empty:
        raise ValueError("No normal training records found.")

    # Lower boundaries use the minimum observed normal values.
    trace_length_lower = int(normal["trace_length"].min())

    unique_events_lower = int(
        normal["unique_event_count"].min()
    )

    # Upper boundaries use the 99.5th percentile.
    trace_length_upper = float(
        normal["trace_length"].quantile(
            UPPER_TAIL_QUANTILE
        )
    )

    unique_events_upper = float(
        normal["unique_event_count"].quantile(
            UPPER_TAIL_QUANTILE
        )
    )

    # Identify events never observed in normal training blocks.
    unseen_events = [
        column
        for column in EVENT_COLUMNS
        if normal[column].max() == 0
    ]

    profile = {
        "upper_tail_quantile": UPPER_TAIL_QUANTILE,

        "trace_length_lower": trace_length_lower,
        "trace_length_upper": trace_length_upper,

        "unique_events_lower": unique_events_lower,
        "unique_events_upper": unique_events_upper,

        "unseen_events": unseen_events,
    }

    return profile

def predict_anomalies(
    test_features: pd.DataFrame,
    profile: dict,
) -> pd.DataFrame:
    """
    Apply the predefined statistical rules.

    Does not access or use ground-truth test labels.
    """

    required_columns = [
        "trace_length",
        "unique_event_count",
        *profile["unseen_events"],
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in test_features.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing prediction features: {missing_columns}"
        )

    # Rule 1: Unusually short or long traces.
    trace_length_flag = (
        test_features["trace_length"].lt(
            profile["trace_length_lower"]
        )
        |
        test_features["trace_length"].gt(
            profile["trace_length_upper"]
        )
    )

    # Rule 2: Unusually low or high event diversity.
    unique_event_flag = (
        test_features["unique_event_count"].lt(
            profile["unique_events_lower"]
        )
        |
        test_features["unique_event_count"].gt(
            profile["unique_events_upper"]
        )
    )

    # Rule 3: Presence of event types never observed in
    # normal training blocks.
    if profile["unseen_events"]:
        unseen_event_flag = (
            test_features[profile["unseen_events"]]
            .gt(0)
            .any(axis=1)
        )
    else:
        unseen_event_flag = pd.Series(
            False,
            index=test_features.index,
        )

    predictions = pd.DataFrame(index=test_features.index)

    predictions["flag_trace_length"] = trace_length_flag
    predictions["flag_unique_event_count"] = unique_event_flag
    predictions["flag_unseen_event"] = unseen_event_flag

    rule_columns = [
        "flag_trace_length",
        "flag_unique_event_count",
        "flag_unseen_event",
    ]

    predictions["anomaly_rule_count"] = (
        predictions[rule_columns].sum(axis=1)
    )

    predictions["anomaly_prediction"] = (
        predictions[rule_columns]
        .any(axis=1)
        .map({
            True: "Anomaly",
            False: "Normal",
        })
    )

    return predictions.reset_index(drop=True)


def main():

    training = load_training_data()

    normal_count = int(
        (training["anomaly_label"] == "Normal").sum()
    )

    profile = derive_normal_profile(training)

    print("\n========== STATISTICAL BASELINE PROFILE ==========")

    print(f"Training blocks: {len(training):,}")
    print(f"Normal training blocks: {normal_count:,}")

    print(
        "\nUpper-tail percentile:",
        profile["upper_tail_quantile"],
    )

    print("\nTrace length boundaries:")
    print("Lower:", profile["trace_length_lower"])
    print("Upper:", profile["trace_length_upper"])

    print("\nUnique event boundaries:")
    print("Lower:", profile["unique_events_lower"])
    print("Upper:", profile["unique_events_upper"])

    print("\nEvents never observed in normal training:")
    print(profile["unseen_events"])

    print("\nBaseline profile generated successfully.")

    # Load held-out numerical inputs only.
    # Ground-truth labels are deliberately not loaded here.
    test_features = pd.read_csv(X_TEST_FILE)

    test_metadata = pd.read_csv(
        TEST_METADATA_FILE,
        usecols=["BlockId"],
        dtype={"BlockId": "string"},
    )

    if len(test_features) != len(test_metadata):
        raise ValueError("Test features and metadata row counts differ.")

    # Generate predictions using the fixed training-derived rules.
    predictions = predict_anomalies(
        test_features,
        profile,
    )

    predictions.insert(
        0,
        "BlockId",
        test_metadata["BlockId"].reset_index(drop=True),
    )

    # Save the predictions and the exact statistical profile.
    predictions_path = PROCESSED_DIR / "baseline_predictions.csv"
    profile_path = PROCESSED_DIR / "baseline_profile.json"

    predictions.to_csv(
        predictions_path,
        index=False,
    )

    profile_path.write_text(
        json.dumps(profile, indent=4),
        encoding="utf-8",
    )

    print("\n========== BASELINE PREDICTIONS ==========")

    print(f"Test blocks processed: {len(predictions):,}")

    print("\nPrediction distribution:")
    print(
        predictions["anomaly_prediction"]
        .value_counts()
        .to_string()
    )

    print("\nRule trigger counts (rules can overlap):")

    for column in [
        "flag_trace_length",
        "flag_unique_event_count",
        "flag_unseen_event",
    ]:
        print(
            f"{column}: "
            f"{int(predictions[column].sum()):,}"
        )

    print("\nAnomaly rule-count distribution:")
    print(
        predictions["anomaly_rule_count"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nSaved predictions:", predictions_path)
    print("Saved profile:", profile_path)


if __name__ == "__main__":
    main()
