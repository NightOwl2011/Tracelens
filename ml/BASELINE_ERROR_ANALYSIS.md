
# TraceLens — Statistical Baseline Error Analysis

## 1. Evaluation Setup

Dataset: LogHub HDFS_v1

Test records: 115,013

Positive class: Anomaly

Baseline: Normal-profile statistical threshold rules.

Thresholds were derived exclusively from Normal training blocks.

The test set was not used for threshold selection or modification.

## 2. Evaluation Results

| Metric | Result |
|---|---:|
| True Positives | 2,203 |
| True Negatives | 111,305 |
| False Positives | 340 |
| False Negatives | 1,165 |
| Precision | 0.8663 |
| Recall | 0.6541 |
| F1-score | 0.7454 |

## 3. Confusion Matrix

| Actual / Predicted | Normal | Anomaly |
|---|---:|---:|
| Normal | 111,305 | 340 |
| Anomaly | 1,165 | 2,203 |

## 4. False Positive Analysis

There were 340 false positives.

- Mean trace length: 43.41
- Median trace length: 37
- Mean unique event count: 10.30

Rule activation within false positives:

- Trace-length rule: 304
- Event-diversity rule: 61
- Previously unseen event rule: 0

Rule activations can overlap.

E2, E3 and E4 were more frequently present in false positives than correctly classified normal blocks.

This indicates that the baseline can mistake unusual but legitimate event behaviour for anomalies.

## 5. False Negative Analysis

There were 1,165 false negatives.

- Mean trace length: 21.59
- Median trace length: 20
- Mean unique event count: 8.42

Their trace lengths ranged from 14 to 36.

Their unique event counts ranged from 6 to 10.

These blocks satisfied none of the three anomaly rules.

Notable event-frequency differences between missed and detected anomalies:

- E20 occurred in 70.47% of missed anomalies versus 9.94% of detected anomalies.
- E9 occurred in 100% of missed anomalies versus 42.53% of detected anomalies.
- E26 occurred in 100% of missed anomalies versus 42.53% of detected anomalies.
- E11 occurred in 100% of missed anomalies versus 42.76% of detected anomalies.

These are descriptive observations, not evidence of causal relationships.

## 6. Interpretation

The statistical baseline identifies many obvious deviations from
normal training behaviour.

Its precision is 86.63%, but recall is 65.41%.

The relatively high false-negative count indicates that some anomalous
blocks resemble normal blocks when considering only trace length,
event diversity and previously unseen event types.

## 7. Limitations

1. Fixed statistical thresholds cannot capture every unusual pattern.
2. Rare events observed even once in normal training are not considered
   completely unseen.
3. Event ordering and timing are not represented.
4. Different blocks can have identical numerical feature vectors.
5. The baseline does not model complex interactions between event types.

## 8. Day 5 Motivation

Isolation Forest will be evaluated using the same held-out test split
and the same numerical feature inputs.

Its results will be compared with this saved statistical baseline.

The baseline thresholds and predictions remain unchanged.
