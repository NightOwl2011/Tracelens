
# Dataset Provenance — HDFS_v1

## 1. Dataset Information

- Dataset: HDFS_v1
- Project: TraceLens
- Provider: LogHub / LOGPAI
- System: Hadoop Distributed File System (HDFS)
- Dataset type: Labelled system logs
- Source environment: Private cloud with benchmark workloads

## 2. Official Sources

- LogHub repository:
  https://github.com/logpai/loghub

- HDFS dataset documentation:
  https://github.com/logpai/loghub/tree/master/HDFS

- Zenodo dataset record:
  https://zenodo.org/records/8196385

- Downloaded archive:
  HDFS_v1.zip

## 3. Dataset Description

The dataset contains raw HDFS system logs generated
using benchmark workloads.

Logs are grouped into traces according to HDFS block IDs.

Each block-level trace has a ground-truth label:
- Normal
- Anomaly

The labels were manually generated using handcrafted rules.

## 4. Files Used or Inspected

- HDFS.log
  Original raw system logs.

- preprocessed/anomaly_label.csv
  Official block-level ground-truth labels.

- preprocessed/Event_traces.csv
  Preprocessed event sequences and additional trace information.

- preprocessed/HDFS.log_templates.csv
  Event template definitions.

- README.md
  Dataset documentation and citation information.

Other archived files will be documented when used.

## 5. Initial Dataset Inspection

Block-level traces: 575061

Normal traces: 558223

Anomalous traces: 16838

Event-trace records matched to ground-truth blocks: 575061

Missing ground-truth block matches: 0

Observed label mapping:
- Normal = Success
- Anomaly = Fail

Anomaly proportion: approximately 2.93%

These figures describe the inspected dataset snapshot.

## 6. Data Licence and Attribution

LogHub datasets are freely available for research
or academic work, subject to the conditions stated
in the official LogHub licence.

Any usage or distribution must:
- Refer to the official LogHub repository.
- Cite the LogHub research paper where applicable.
- Include the licence notice in dataset copies.

No separate SPDX licence identifier is assumed.

## 7. Research Citations

Wei Xu, Ling Huang, Armando Fox, David Patterson,
Michael Jordan.

Detecting Large-Scale System Problems by Mining
Console Logs. SOSP, 2009.

Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu,
Michael R. Lyu.

Loghub: A Large Collection of System Log Datasets
for AI-driven Log Analytics. ISSRE, 2023.

## 8. Dataset Integrity

Archive: HDFS_v1.zip

Expected MD5:
76a24b4d9a6164d543fb275f89773260

Local checksum verification: Pending confirmation.
