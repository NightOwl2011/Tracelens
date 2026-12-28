
# HDFS DataNode Administration and Maintenance

## Source Information

- Source ID: hdfs_datanode_admin_3_5_0
- Source: Apache Hadoop HDFS DataNode Admin Guide
- Organization: Apache Software Foundation
- Version: 3.5.0
- URL: https://hadoop.apache.org/docs/r3.5.0/hadoop-project-dist/hadoop-hdfs/HdfsDataNodeAdminGuide.html
- Sections: Overview, Cluster-level settings, Metrics
- Attribution: Apache Software Foundation, Apache Hadoop documentation.
- Accessed: 2026-12-28

## DataNode States

HDFS maintains two categories of DataNode state.

### Liveness states

- LIVE: The DataNode is considered available.
- DEAD: The DataNode is considered unavailable.
- STALE: The DataNode is considered stale.

### Administrative states

- NORMAL: The DataNode is in service.
- DECOMMISSION_INPROGRESS: The DataNode is undergoing decommissioning.
- DECOMMISSIONED: The DataNode has completed decommissioning.
- ENTERING_MAINTENANCE: The DataNode is entering maintenance.
- IN_MAINTENANCE: The DataNode is in maintenance.

Liveness and administrative state describe different aspects
of a DataNode and should not be treated as interchangeable.

## Decommissioning

Decommissioning is used when an administrator wants to
remove a DataNode from the cluster.

The node first enters DECOMMISSION_INPROGRESS.

HDFS replicates its blocks elsewhere according to the
replication requirements.

After the required block replication is completed, the
node transitions to DECOMMISSIONED.

The administrator can then shut down the node for
long-term maintenance or repair.

## Maintenance State

Maintenance state is intended for shorter maintenance
operations.

A DataNode first transitions into ENTERING_MAINTENANCE.

When its blocks satisfy the configured minimum replication
requirement elsewhere, it can transition into IN_MAINTENANCE.

Maintenance operations have a configurable maximum duration.

HDFS can automatically transition a node out of maintenance
when the configured timeout expires.

## Diagnostic Commands

Generate a cluster report:

    hdfs dfsadmin -report

Show DataNodes undergoing decommissioning:

    hdfs dfsadmin -report -decommissioning

Show DataNodes entering maintenance:

    hdfs dfsadmin -report -enteringmaintenance

Show DataNodes in maintenance:

    hdfs dfsadmin -report -inmaintenance

Inspect maintenance state for a filesystem path:

    hdfs fsck /path/to/directory -maintenance

## Troubleshooting Interpretation

- A DataNode in decommissioning state may be undergoing
  planned removal rather than experiencing an unexpected failure.
- A DataNode entering maintenance may temporarily affect
  replica availability.
- Prolonged decommissioning may warrant investigation of
  block replication progress.
- A maintenance timeout may explain an administrative
  state transition.

These observations should be correlated with cluster
configuration and operational logs.

## Important Limitations

Decommissioning and maintenance are distinct administrative
operations.

A DataNode being under maintenance does not necessarily
indicate a hardware failure.

Replication requirements and maintenance configuration
affect state transitions.

## Search Keywords

DataNode, decommissioning, maintenance, live DataNode,
dead DataNode, stale DataNode, replication, cluster
administration, maintenance timeout, IN_SERVICE,
DECOMMISSION_INPROGRESS, IN_MAINTENANCE.

