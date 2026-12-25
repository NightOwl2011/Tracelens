
from pathlib import Path

import pandas as pd

from ml.feature_engineering import EVENT_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PREDICTIONS_FILE = PROCESSED_DIR / "baseline_predictions.csv"
TEST_METADATA_FILE = PROCESSED_DIR / "test_metadata.csv"
FEATURES_FILE = PROCESSED_DIR / "block_features.csv"


def main():

    predictions = pd.read_csv(
        PREDICTIONS_FILE,
        dtype={
            "BlockId": "string",
            "anomaly_prediction": "string",
        },
    )

    metadata = pd.read_csv(
        TEST_METADATA_FILE,
        dtype={
            "BlockId": "string",
            "anomaly_label": "string",
        },
    )

    feature_columns = [
        "BlockId",
        "trace_length",
        "unique_event_count",
        *EVENT_COLUMNS,
    ]

    features = pd.read_csv(
        FEATURES_FILE,
        usecols=feature_columns,
        dtype={"BlockId": "string"},
    )

    # Attach actual labels to predictions using BlockId.
    evaluation = metadata.merge(
        predictions,
        on="BlockId",
        how="inner",
        validate="one_to_one",
    )

    # Attach numerical features for error investigation.
    evaluation = evaluation.merge(
        features,
        on="BlockId",
        how="inner",
        validate="one_to_one",
    )

    if len(evaluation) != len(metadata):
        raise ValueError("Not all test records were matched.")

    # Categorise the four possible prediction outcomes.
    actual = evaluation["anomaly_label"]
    predicted = evaluation["anomaly_prediction"]

    evaluation["result"] = "TN"

    evaluation.loc[
        (actual == "Normal") & (predicted == "Anomaly"),
        "result",
    ] = "FP"

    evaluation.loc[
        (actual == "Anomaly") & (predicted == "Normal"),
        "result",
    ] = "FN"

    evaluation.loc[
        (actual == "Anomaly") & (predicted == "Anomaly"),
        "result",
    ] = "TP"

    print("\n========== CLASSIFICATION BREAKDOWN ==========")

    print(
        evaluation["result"]
        .value_counts()
        .reindex(["TP", "TN", "FP", "FN"], fill_value=0)
        .to_string()
    )

    false_positives = evaluation[
        evaluation["result"] == "FP"
    ].copy()

    false_negatives = evaluation[
        evaluation["result"] == "FN"
    ].copy()

    true_positives = evaluation[
        evaluation["result"] == "TP"
    ].copy()

    true_negatives = evaluation[
        evaluation["result"] == "TN"
    ].copy()

    # Compare the basic behaviour of error groups.
    print("\n========== TRACE CHARACTERISTICS ==========")

    for name, group in [
        ("False Positives", false_positives),
        ("False Negatives", false_negatives),
        ("True Positives", true_positives),
        ("True Negatives", true_negatives),
    ]:

        if group.empty:
            continue

        print(f"\n{name}: {len(group):,} blocks")

        print(
            group[
                ["trace_length", "unique_event_count"]
            ].describe(
                percentiles=[0.50, 0.90, 0.95]
            ).round(2).to_string()
        )

    # Inspect which rules activated for false positives.
    rule_columns = [
        "flag_trace_length",
        "flag_unique_event_count",
        "flag_unseen_event",
    ]

    print("\n========== FALSE POSITIVE RULE ACTIVATIONS ==========")

    for column in rule_columns:
        print(
            f"{column}: "
            f"{int(false_positives[column].sum()):,}"
        )

    print("\nFalse-positive rule-count distribution:")

    print(
        false_positives["anomaly_rule_count"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # Compare event occurrence patterns between error and
    # correctly classified blocks of the same actual class.
    def compare_event_patterns(left, right, left_name, right_name):

        if left.empty or right.empty:
            print(f"\nCannot compare {left_name} and {right_name}.")
            return

        results = []

        for event in EVENT_COLUMNS:

            # E22 is constant and has no distinguishing value.
            if event == "E22":
                continue

            left_values = left[event]
            right_values = right[event]

            left_nonzero = left_values.gt(0).mean() * 100
            right_nonzero = right_values.gt(0).mean() * 100

            results.append({
                "event": event,
                f"{left_name}_nonzero_%": round(left_nonzero, 2),
                f"{right_name}_nonzero_%": round(right_nonzero, 2),
                "difference_pp": round(
                    left_nonzero - right_nonzero, 2
                ),
                f"{left_name}_mean": round(left_values.mean(), 3),
                f"{right_name}_mean": round(right_values.mean(), 3),
            })

        comparison = pd.DataFrame(results)

        comparison["absolute_difference"] = (
            comparison["difference_pp"].abs()
        )

        comparison = comparison.sort_values(
            "absolute_difference",
            ascending=False,
        )

        print(
            comparison.head(10)
            .drop(columns="absolute_difference")
            .to_string(index=False)
        )

    print("\n========== MISSED ANOMALIES VS DETECTED ANOMALIES ==========")

    compare_event_patterns(
        false_negatives,
        true_positives,
        "missed",
        "detected",
    )

    print("\n========== FALSE ALARMS VS CORRECT NORMAL BLOCKS ==========")

    compare_event_patterns(
        false_positives,
        true_negatives,
        "false_alarm",
        "correct_normal",
    )

    # Show representative misclassified blocks.
    print("\n========== SAMPLE FALSE POSITIVES ==========")

    print(
        false_positives[
            [
                "BlockId",
                "trace_length",
                "unique_event_count",
                "anomaly_rule_count",
                *rule_columns,
            ]
        ]
        .sort_values(
            "anomaly_rule_count",
            ascending=False,
        )
        .head(10)
        .to_string(index=False)
    )

    print("\n========== SAMPLE FALSE NEGATIVES ==========")

    print(
        false_negatives[
            [
                "BlockId",
                "trace_length",
                "unique_event_count",
                *rule_columns,
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    print("\nError analysis completed.")


if __name__ == "__main__":
    main()
