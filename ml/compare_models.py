import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

BASELINE_METRICS = PROCESSED_DIR / "baseline_metrics.json"
IF_METRICS = PROCESSED_DIR / "isolation_forest_metrics.json"

IF_ERRORS = PROCESSED_DIR / "isolation_forest_errors.csv"
X_TEST_FILE = PROCESSED_DIR / "X_test.csv"
TEST_METADATA = PROCESSED_DIR / "test_metadata.csv"

COMPARISON_CSV = PROCESSED_DIR / "model_comparison.csv"
COMPARISON_JSON = PROCESSED_DIR / "model_comparison.json"
COMPARISON_MD = PROCESSED_DIR / "MODEL_COMPARISON.md"

REPRESENTATIVE_ERRORS = (
    PROCESSED_DIR / "isolation_forest_representative_errors.csv"
)


def load_metrics():

    baseline = json.loads(
        BASELINE_METRICS.read_text(encoding="utf-8")
    )

    isolation_forest = json.loads(
        IF_METRICS.read_text(encoding="utf-8")
    )

    if baseline["test_records"] != isolation_forest["test_records"]:
        raise ValueError("Models were evaluated on different test sets.")

    if baseline["positive_class"] != isolation_forest["positive_class"]:
        raise ValueError("Positive classes do not match.")

    return baseline, isolation_forest


def build_comparison(baseline, isolation_forest):

    models = {
        "Statistical Baseline": baseline,
        "Isolation Forest": isolation_forest,
    }

    rows = []

    for name, metrics in models.items():

        rows.append({
            "model": name,
            "test_records": metrics["test_records"],
            "true_positive": metrics["true_positive"],
            "true_negative": metrics["true_negative"],
            "false_positive": metrics["false_positive"],
            "false_negative": metrics["false_negative"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "total_errors": (
                metrics["false_positive"]
                + metrics["false_negative"]
            ),
        })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(COMPARISON_CSV, index=False)

    differences = {}

    for metric in ["precision", "recall", "f1_score"]:
        differences[metric] = (
            isolation_forest[metric] - baseline[metric]
        )

    report_data = {
        "evaluation_setup": {
            "test_records": baseline["test_records"],
            "positive_class": "Anomaly",
            "features": 30,
        },
        "models": models,
        "isolation_forest_minus_baseline": differences,
    }

    COMPARISON_JSON.write_text(
        json.dumps(report_data, indent=4),
        encoding="utf-8",
    )

    return comparison, differences


def extract_representative_errors():

    errors = pd.read_csv(
        IF_ERRORS,
        dtype={
            "BlockId": "string",
            "anomaly_label": "string",
            "prediction": "string",
        },
    )

    X_test = pd.read_csv(X_TEST_FILE)

    metadata = pd.read_csv(
        TEST_METADATA,
        usecols=["BlockId"],
        dtype={"BlockId": "string"},
    )

    if len(X_test) != len(metadata):
        raise ValueError("Test feature and metadata lengths differ.")

    if metadata["BlockId"].duplicated().any():
        raise ValueError("Duplicate test BlockIds.")

    if errors["BlockId"].duplicated().any():
        raise ValueError("Duplicate error BlockIds.")

    # Restore identifiers to the existing feature matrix.
    # This relies on the verified row alignment from Day 3.
    features = X_test.copy()

    features.insert(
        0,
        "BlockId",
        metadata["BlockId"].to_numpy(),
    )

    # Select representative false positives.
    false_positives = errors.loc[
        errors["result"] == "FP"
    ].sort_values(
        ["anomaly_score", "BlockId"],
        ascending=[False, True],
        kind="stable",
    ).head(10).copy()

    false_positives["selection_reason"] = (
        "Highest anomaly scores among false positives"
    )

    # Select the most suspicious missed anomalies.
    false_negatives = errors.loc[
        errors["result"] == "FN"
    ].sort_values(
        ["anomaly_score", "BlockId"],
        ascending=[False, True],
        kind="stable",
    ).head(10).copy()

    false_negatives["selection_reason"] = (
        "Highest anomaly scores among false negatives"
    )

    representative = pd.concat(
        [false_positives, false_negatives],
        ignore_index=True,
    )

    if not representative.empty:

        representative = representative.merge(
            features,
            on="BlockId",
            how="left",
            validate="one_to_one",
            sort=False,
        )

        if representative["trace_length"].isna().any():
            raise ValueError("Missing representative feature records.")

    representative.to_csv(
        REPRESENTATIVE_ERRORS,
        index=False,
    )

    return false_positives, false_negatives


def create_markdown_report(comparison, differences):

    baseline = comparison.iloc[0]
    isolation_forest = comparison.iloc[1]

    content = f"""# TraceLens — Model Comparison

## Evaluation Setup

- Dataset: LogHub HDFS_v1
- Test records: {int(baseline['test_records']):,}
- Numerical features: 30
- Positive class: Anomaly

## Performance Comparison

| Metric | Statistical Baseline | Isolation Forest |
|---|---:|---:|
| Precision | {baseline['precision']:.4f} | {isolation_forest['precision']:.4f} |
| Recall | {baseline['recall']:.4f} | {isolation_forest['recall']:.4f} |
| F1-score | {baseline['f1_score']:.4f} | {isolation_forest['f1_score']:.4f} |
| True Positives | {int(baseline['true_positive']):,} | {int(isolation_forest['true_positive']):,} |
| True Negatives | {int(baseline['true_negative']):,} | {int(isolation_forest['true_negative']):,} |
| False Positives | {int(baseline['false_positive']):,} | {int(isolation_forest['false_positive']):,} |
| False Negatives | {int(baseline['false_negative']):,} | {int(isolation_forest['false_negative']):,} |
| Total Errors | {int(baseline['total_errors']):,} | {int(isolation_forest['total_errors']):,} |

## Isolation Forest Minus Statistical Baseline

- Precision: {differences['precision'] * 100:+.2f} percentage points
- Recall: {differences['recall'] * 100:+.2f} percentage points
- F1-score: {differences['f1_score'] * 100:+.2f} percentage points

## Interpretation

Both models were evaluated on the same held-out test set.

The statistical baseline currently outperforms
Isolation Forest on precision, recall and F1-score.

This is an observed result for the current feature
representation and model configuration.

It does not establish that Isolation Forest is
universally inferior to statistical methods.

## Error Investigation

Representative Isolation Forest false positives
and false negatives are saved separately in:

`isolation_forest_representative_errors.csv`

These observations are selected by anomaly score
and are intended for descriptive investigation.

## Evaluation Integrity

- Original statistical baseline results are unchanged.
- Isolation Forest predictions were generated before
  test labels were loaded for evaluation.
- Test labels were not used to tune the model.
"""

    COMPARISON_MD.write_text(
        content,
        encoding="utf-8",
    )


def main():

    baseline, isolation_forest = load_metrics()

    comparison, differences = build_comparison(
        baseline,
        isolation_forest,
    )

    fp, fn = extract_representative_errors()

    create_markdown_report(
        comparison,
        differences,
    )

    print("\n========== MODEL COMPARISON ==========")

    print(
        comparison.to_string(
            index=False,
            formatters={
                "precision": "{:.4f}".format,
                "recall": "{:.4f}".format,
                "f1_score": "{:.4f}".format,
            },
    ))

    print("\n========== REPRESENTATIVE ERRORS ==========")

    print(f"Selected false positives: {len(fp)}")
    print(f"Selected false negatives: {len(fn)}")

    print("\n========== GENERATED FILES ==========")

    for path in [
        COMPARISON_CSV,
        COMPARISON_JSON,
        COMPARISON_MD,
        REPRESENTATIVE_ERRORS,
    ]:
        print(path.name)


if __name__ == "__main__":
    main()