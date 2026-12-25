
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PREDICTIONS_FILE = PROCESSED_DIR / "baseline_predictions.csv"
TEST_METADATA_FILE = PROCESSED_DIR / "test_metadata.csv"


def evaluate_baseline():
    """
    Evaluate frozen baseline predictions against canonical test labels.

    Test labels are used only for evaluation, never for threshold selection.
    """

    predictions = pd.read_csv(
        PREDICTIONS_FILE,
        dtype={
            "BlockId": "string",
            "anomaly_prediction": "string",
        },
    )

    test_metadata = pd.read_csv(
        TEST_METADATA_FILE,
        dtype={
            "BlockId": "string",
            "anomaly_label": "string",
        },
    )

    if predictions["BlockId"].duplicated().any():
        raise ValueError("Duplicate BlockIds in predictions.")

    if test_metadata["BlockId"].duplicated().any():
        raise ValueError("Duplicate BlockIds in test metadata.")

    if set(predictions["BlockId"]) != set(test_metadata["BlockId"]):
        raise ValueError("Prediction and test BlockIds do not match.")

    # Join canonical test labels to the frozen predictions.
    evaluation = test_metadata.merge(
        predictions,
        on="BlockId",
        how="inner",
        validate="one_to_one",
        sort=False,
    )

    if len(evaluation) != len(test_metadata):
        raise ValueError("Some test records were lost.")

    allowed_labels = {"Normal", "Anomaly"}

    if not set(evaluation["anomaly_label"].unique()).issubset(
        allowed_labels
    ):
        raise ValueError("Unexpected ground-truth labels.")

    if not set(evaluation["anomaly_prediction"].unique()).issubset(
        allowed_labels
    ):
        raise ValueError("Unexpected prediction labels.")

    actual = evaluation["anomaly_label"]
    predicted = evaluation["anomaly_prediction"]

    # Anomaly is the positive class.
    tp = int(((actual == "Anomaly") & (predicted == "Anomaly")).sum())
    tn = int(((actual == "Normal") & (predicted == "Normal")).sum())
    fp = int(((actual == "Normal") & (predicted == "Anomaly")).sum())
    fn = int(((actual == "Anomaly") & (predicted == "Normal")).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    metrics = {
        "test_records": len(evaluation),
        "positive_class": "Anomaly",
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }

    confusion = pd.DataFrame(
        [
            [tn, fp],
            [fn, tp],
        ],
        index=["Actual_Normal", "Actual_Anomaly"],
        columns=["Predicted_Normal", "Predicted_Anomaly"],
    )

    # Save metrics and confusion matrix.
    (PROCESSED_DIR / "baseline_metrics.json").write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8",
    )

    confusion.to_csv(
        PROCESSED_DIR / "baseline_confusion_matrix.csv"
    )

    # Preserve individual false positives and false negatives.
    errors = evaluation.loc[
        evaluation["anomaly_label"]
        != evaluation["anomaly_prediction"]
    ].copy()

    errors.to_csv(
        PROCESSED_DIR / "baseline_errors.csv",
        index=False,
    )

    print("\n========== STATISTICAL BASELINE EVALUATION ==========")

    print(f"Test records: {len(evaluation):,}")

    print("\nConfusion matrix:")
    print(confusion.to_string())

    print("\n========== METRICS ==========")

    print(f"True Positives: {tp:,}")
    print(f"True Negatives: {tn:,}")
    print(f"False Positives: {fp:,}")
    print(f"False Negatives: {fn:,}")

    print(f"\nPrecision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\n========== ERROR ANALYSIS ==========")

    print(f"Total incorrect predictions: {len(errors):,}")

    print(f"False positives: {fp:,}")
    print(f"False negatives: {fn:,}")

    print("\n========== SAVED RESULTS ==========")

    print("baseline_metrics.json")
    print("baseline_confusion_matrix.csv")
    print("baseline_errors.csv")


if __name__ == "__main__":
    evaluate_baseline()
