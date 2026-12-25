import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PREDICTIONS_FILE = (
    PROCESSED_DIR / "isolation_forest_predictions.csv"
)

METADATA_FILE = (
    PROCESSED_DIR / "test_metadata.csv"
)

CONFIG_FILE = (
    PROJECT_ROOT / "artifacts" / "isolation_forest_config.json"
)


def evaluate_model():

    # Load frozen predictions.
    predictions = pd.read_csv(
        PREDICTIONS_FILE,
        dtype={
            "BlockId": "string",
            "prediction": "string",
        },
    )

    # Load canonical test labels for final evaluation only.
    metadata = pd.read_csv(
        METADATA_FILE,
        dtype={
            "BlockId": "string",
            "anomaly_label": "string",
        },
    )

    config = json.loads(
        CONFIG_FILE.read_text(encoding="utf-8")
    )

    # Validate required prediction columns.
    required_columns = {
        "BlockId",
        "prediction",
        "raw_prediction",
        "anomaly_score",
        "decision_function",
    }

    if not required_columns.issubset(predictions.columns):
        raise ValueError("Required prediction columns are missing.")

    # Validate identifiers.
    if predictions["BlockId"].duplicated().any():
        raise ValueError("Duplicate prediction BlockIds.")

    if metadata["BlockId"].duplicated().any():
        raise ValueError("Duplicate metadata BlockIds.")

    if predictions["BlockId"].isna().any():
        raise ValueError("Missing prediction BlockIds.")

    if set(predictions["BlockId"]) != set(metadata["BlockId"]):
        raise ValueError("Prediction and metadata IDs do not match.")

    # Validate score values.
    score_columns = [
        "anomaly_score",
        "decision_function",
    ]

    for column in score_columns:

        predictions[column] = pd.to_numeric(
            predictions[column],
            errors="raise",
        )

        if not np.isfinite(
            predictions[column].to_numpy()
        ).all():
            raise ValueError(f"Invalid values in {column}.")

    predictions["raw_prediction"] = pd.to_numeric(
        predictions["raw_prediction"],
        errors="raise",
    )

    if not set(predictions["raw_prediction"].unique()).issubset(
        {-1, 1}
    ):
        raise ValueError("Unexpected raw prediction values.")

    if not set(predictions["prediction"].unique()).issubset(
        {"Normal", "Anomaly"}
    ):
        raise ValueError("Unexpected prediction labels.")

    if len(predictions) != len(metadata):
        raise ValueError("Prediction count mismatch.")

    # Confirm that saved predictions match Scikit-learn outputs.
    raw_mapped = predictions["raw_prediction"].map({
    1: "Normal",
    -1: "Anomaly",
}).astype("string")

    saved_predictions = predictions["prediction"].astype("string")

    if not raw_mapped.equals(saved_predictions):
        mismatch = raw_mapped.ne(saved_predictions)

        print("\nPrediction mapping mismatches:")
        print(
            predictions.loc[
                mismatch,
                ["BlockId", "raw_prediction", "prediction"]
            ].head(10)
        )

        raise ValueError(
            "Raw predictions and mapped labels genuinely disagree."
        )

    score_mapped = np.where(
        predictions["decision_function"] < 0,
        "Anomaly",
        "Normal",
    )

    if not np.array_equal(
        score_mapped,
        predictions["prediction"].to_numpy(),
    ):
        raise ValueError("Decision scores and predictions disagree.")

    # Join labels with frozen predictions.
    evaluation = metadata.merge(
        predictions,
        on="BlockId",
        how="inner",
        validate="one_to_one",
        sort=False,
    )

    if len(evaluation) != len(metadata):
        raise ValueError("Some test records were lost.")

    actual = evaluation["anomaly_label"]
    predicted = evaluation["prediction"]

    if not set(actual.unique()).issubset({"Normal", "Anomaly"}):
        raise ValueError("Unexpected ground-truth labels.")

    # Anomaly is the positive class.
    tp = int(
        ((actual == "Anomaly") & (predicted == "Anomaly")).sum()
    )

    tn = int(
        ((actual == "Normal") & (predicted == "Normal")).sum()
    )

    fp = int(
        ((actual == "Normal") & (predicted == "Anomaly")).sum()
    )

    fn = int(
        ((actual == "Anomaly") & (predicted == "Normal")).sum()
    )

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    # Save evaluation metrics.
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
        "predicted_anomaly_count": tp + fp,
        "actual_anomaly_count": tp + fn,
        "contamination": config["contamination"],
    }

    confusion = pd.DataFrame(
        [
            [tn, fp],
            [fn, tp],
        ],
        index=["Actual_Normal", "Actual_Anomaly"],
        columns=["Predicted_Normal", "Predicted_Anomaly"],
    )

    # Save confusion matrix.
    confusion.to_csv(
        PROCESSED_DIR / "isolation_forest_confusion_matrix.csv"
    )

    # Preserve all false positives and false negatives.
    errors = evaluation.loc[
        evaluation["anomaly_label"] != evaluation["prediction"]
    ].copy()

    errors["result"] = np.where(
        errors["anomaly_label"] == "Normal",
        "FP",
        "FN",
    )

    errors.to_csv(
        PROCESSED_DIR / "isolation_forest_errors.csv",
        index=False,
    )

    (PROCESSED_DIR / "isolation_forest_metrics.json").write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8",
    )

    # Display results.
    print("\n========== ISOLATION FOREST EVALUATION ==========")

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

    print("\n========== ERROR COUNTS ==========")

    print(f"Total errors: {len(errors):,}")
    print(f"False Positives: {fp:,}")
    print(f"False Negatives: {fn:,}")

    print("\n========== SAVED RESULTS ==========")

    print("isolation_forest_metrics.json")
    print("isolation_forest_confusion_matrix.csv")
    print("isolation_forest_errors.csv")


if __name__ == "__main__":
    evaluate_model()