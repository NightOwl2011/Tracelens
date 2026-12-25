
# TraceLens Statistical Baseline

## Objective
Establish an explainable statistical anomaly detector using
normal HDFS training traces.

## Reference population
Only Normal-labelled training blocks are used to derive thresholds.

Training normal blocks: 446,578.

## Detection rules

A block is predicted as Anomaly if at least one condition is true.

### Rule 1: Trace length

- Lower boundary: 13
- Upper boundary: 36
- Flag if trace_length < 13 or trace_length > 36.

The upper boundary is the 99.5th percentile of normal
training trace lengths. The lower boundary is the observed
minimum normal training value.

### Rule 2: Unique event count

- Lower boundary: 5
- Upper boundary: 10
- Flag if unique_event_count < 5 or unique_event_count > 10.

The upper boundary is the 99.5th percentile of normal
training event diversity. The lower boundary is the observed
minimum normal training value.

### Rule 3: Previously unseen event types

Flag a block if it contains any event whose maximum
occurrence count across Normal training blocks was zero.

Event types:
E1, E7, E8, E10, E12, E13, E14, E15, E17, E19, E24, E29.

## Prediction logic

The prediction is Anomaly if any of the three rules triggers.
Otherwise, the prediction is Normal.

Rules are fixed before evaluating the held-out test set.

## Limitations

- Statistical thresholds simplify complex system behaviour.
- Multiple rules may trigger for the same block.
- Event ordering and timing are not represented.
- The rules may generate false positives.
- Thresholds are not claimed to be optimal.

## Evaluation

The untouched test set will be evaluated using:
- Confusion matrix
- Precision
- Recall
- F1-score

No test labels are used to derive or adjust the rules.
