
# DataNode Heartbeats and Block Re-Replication

## Source Information

- Source ID: hdfs_architecture_3_5_0
- Source: Apache Hadoop HDFS Architecture
- Organization: Apache Software Foundation
- Version: 3.5.0
- URL: https://hadoop.apache.org/docs/r3.5.0/hadoop-project-dist/hadoop-hdfs/HdfsDesign.html
- Sections:
  - Robustness
  - Data Disk Failure, Heartbeats and Re-Replication
  - Data Integrity
- Attribution: Apache Software Foundation, Apache Hadoop documentation.
- Accessed: 2026-12-28

## Technical Summary

HDFS uses heartbeat messages to monitor DataNode availability.

Each DataNode periodically sends heartbeat messages to the NameNode. When the NameNode does not receive recent heartbeats from a DataNode, it can mark that DataNode as dead.

A network partition can cause a DataNode to lose connectivity with the NameNode. Therefore, a missing heartbeat does not necessarily prove that the physical server has failed.

When a DataNode is marked dead, HDFS no longer sends new I/O requests to that node. Data registered on that DataNode is considered unavailable to HDFS.

## Block Re-Replication

When a DataNode becomes unavailable, some HDFS blocks may have fewer replicas than their configured replication factor.

The NameNode tracks blocks that require additional replicas and initiates re-replication when necessary.

Possible reasons for re-replication include:

- A DataNode becoming unavailable.
- A replica becoming corrupted.
- A DataNode disk failure.
- An increase in the replication factor of a file.

## Heartbeat Timeout

The Apache Hadoop 3.5.0 architecture documentation describes a conservatively long default timeout of over 10 minutes before marking DataNodes dead.

This helps avoid unnecessary replication activity when DataNode states fluctuate temporarily.

Hadoop also supports configurable stale-node handling for performance-sensitive workloads.

## Data Integrity

HDFS uses checksums to verify data integrity.

When a client reads block data, it verifies the received contents against the associated checksum information.

When a checksum mismatch is detected, the client can retrieve the block from another DataNode containing a replica.

## Troubleshooting Interpretation

The following observations may be useful when investigating HDFS anomalies:

- Missing heartbeat messages may indicate communication loss or an unavailable DataNode.
- A dead DataNode may be associated with blocks becoming under-replicated.
- Re-replication activity may indicate unavailable or corrupted replicas.
- Checksum mismatches may indicate data-integrity problems.
- Repeated heartbeat interruptions may warrant investigation of network connectivity, DataNode health and storage status.

These signals do not independently establish the underlying root cause.

## Important Limitations

A missing heartbeat alone cannot distinguish a physical server failure from a network partition.

Under-replication does not automatically establish which component caused the problem.

Further investigation of DataNode status, NameNode logs, storage health and block reports may be necessary.

## Search Keywords

DataNode, NameNode, heartbeat, missing heartbeat, dead DataNode,
network partition, block replication, under-replicated blocks,
re-replication, disk failure, corrupted replica, checksum mismatch.
