# TraceLens — Isolation Forest Detection Rules

## 1. Objective

Implement an Isolation Forest anomaly detector
using numerical HDFS block-level features.

## 2. Training Data

Dataset: LogHub HDFS_v1

Training records: 460,048

Normal training records: 446,578

Anomalous training records: 13,470

Model input: X_train.csv

Numerical features: 30

BlockId and anomaly_label are excluded from model inputs.

## 3. Model Configuration

Algorithm: Isolation Forest

Number of estimators: 100

Random state: 42

Number of jobs: -1

Max samples: auto

Feature fraction: 1.0

## 4. Contamination Selection

Contamination was selected using the
anomaly prevalence in the training metadata.

Formula:

contamination =
anomalous training records / total training records

contamination = 13,470 / 460,048

contamination = 0.029280 approximately

This represents approximately 2.928% of
the training population.

Training labels are used only to select
the contamination parameter.

The Isolation Forest fit operation receives
only the numerical X_train feature matrix.

It does not receive ground-truth labels.

## 5. Prediction Rules

Scikit-learn prediction:

+1 = Normal
-1 = Anomaly

Anomaly score:

anomaly_score = -score_samples(X)

Higher anomaly scores indicate greater
anomaly severity.

The decision function uses:

Negative value = Anomaly
Zero or positive value = Normal

## 6. Test Data Protection

The test feature matrix is used only for
generating held-out predictions and evaluation.

Test ground-truth labels are not used for:

- Model training
- Contamination selection
- Threshold modification
- Model configuration

The statistical baseline remains unchanged.

## 7. Limitations

1. The contamination parameter assumes that
   training anomaly prevalence is a reasonable
   threshold calibration reference.

2. The actual proportion flagged in unseen
   test data may differ from the configured
   contamination.

3. The model uses numerical event counts and
   does not directly represent event ordering
   or timestamps.

4. Isolation Forest predictions do not
   establish the root cause of an incident.

5. Results depend on feature representation,
   model configuration and data distribution.