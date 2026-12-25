
# TraceLens — HDFS Feature Data Dictionary

## 1. Dataset Overview

TraceLens uses the LogHub HDFS_v1 preprocessed dataset.

Each record represents one HDFS block-level trace.

- Total records: 575,061
- Ground-truth source: anomaly_label.csv
- Feature source: Event_occurrence_matrix.csv
- Event types: E1–E29
- Numerical features in complete table: 31
- Numerical model inputs: 30
- Identifier columns: BlockId
- Target column: anomaly_label

## 2. Column Definitions

| Column | Data type | Description | Role |
|---|---|---|---|
| BlockId | String | Unique HDFS block identifier | Metadata only |
| trace_length | Integer | Total number of events in the block | Feature |
| unique_event_count | Integer | Number of distinct event types occurring in the block | Feature |
| E1–E29 | Integer | Number of occurrences of the corresponding event ID in the block | Features |
| anomaly_label | Category | Canonical Normal or Anomaly ground-truth label | Target |

## 3. Feature Calculations

### Trace length

Calculated by summing all event occurrence counts.

trace_length = E1 + E2 + ... + E29

### Unique event count

Calculated by counting the number of event types with an occurrence count greater than zero.

unique_event_count = count(Ei > 0)

### Event frequency features

Each E1–E29 column stores the frequency of its corresponding event ID within one HDFS block.

The event IDs can be mapped to their log templates using HDFS.log_templates.csv.

## 4. Ground-truth Labels

The canonical target comes exclusively from anomaly_label.csv.

| Original label | Meaning |
|---|---|
| Normal | Normal HDFS block |
| Anomaly | Anomalous HDFS block |

The Event_traces.csv and Event_occurrence_matrix.csv Label columns are not used as model targets.

The Type column is excluded because its values reveal the ground-truth class in this dataset.

## 5. Excluded Columns

| Column | Reason |
|---|---|
| BlockId | Identifier, not a predictive feature |
| Label | Potential target leakage |
| Type | Reveals ground-truth class |
| E22 | Constant value of 1 across all 575,061 blocks |

E22 is retained in the complete labelled feature table for traceability but excluded from the numerical model input matrix.

## 6. Model Input Configuration

The final model input contains 30 numerical columns:

- trace_length
- unique_event_count
- E1–E29, excluding E22

The target is stored separately as anomaly_label.

BlockId is retained separately for trace identification and investigation.

## 7. Dataset Split

A reproducible stratified split is used.

| Parameter | Value |
|---|---|
| Training proportion | 80% |
| Testing proportion | 20% |
| Random seed | 42 |
| Stratification column | anomaly_label |

### Training set

- Total blocks: 460,048
- Normal: 446,578
- Anomaly: 13,470

### Testing set

- Total blocks: 115,013
- Normal: 111,645
- Anomaly: 3,368

Both partitions preserve approximately 97.07% Normal and 2.93% Anomaly observations.

## 8. Data Quality and Limitations

- No missing feature values were found.
- No duplicate BlockIds were found.
- No negative or non-integer event counts were found.
- All derived features were verified against the original event counts.
- E22 is constant and excluded from model inputs.
- Repeated numerical feature patterns exist across different blocks.
- Nine numerical feature patterns contain both Normal and Anomaly labels.
- The occurrence-based representation does not preserve event ordering or timing.

These limitations should be considered when evaluating anomaly detection performance.

## 9. Generated Files

| File | Purpose |
|---|---|
| block_features.csv | Complete labelled feature table |
| X_train.csv | Training numerical features |
| X_test.csv | Testing numerical features |
| train_metadata.csv | Training BlockId and target |
| test_metadata.csv | Testing BlockId and target |

Generated datasets are stored under data/processed/ and excluded from Git.
