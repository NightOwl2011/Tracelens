
# HDFS Diagnostic Commands

## Source Information

- Source ID: hdfs_commands_3_5_0
- Source: Apache Hadoop HDFS Commands Guide
- Organization: Apache Software Foundation
- Version: 3.5.0
- URL: https://hadoop.apache.org/docs/r3.5.0/hadoop-project-dist/hadoop-hdfs/HDFSCommands.html
- Sections: fsck, dfsadmin
- Attribution: Apache Software Foundation, Apache Hadoop documentation.
- Accessed: 2026-12-28

## HDFS Filesystem Check

HDFS provides the fsck command to inspect filesystem
consistency and block information.

Basic command:

    hdfs fsck /

Inspect files and their blocks:

    hdfs fsck / -files -blocks

List locations of block replicas:

    hdfs fsck / -files -blocks -locations

List missing blocks and associated files:

    hdfs fsck / -list-corruptfileblocks

## DataNode Administration

The dfsadmin command provides cluster-level administrative
information.

Generate a cluster report:

    hdfs dfsadmin -report

Show dead DataNodes:

    hdfs dfsadmin -report -dead

Show decommissioning DataNodes:

    hdfs dfsadmin -report -decommissioning

Check NameNode Safemode:

    hdfs dfsadmin -safemode get

## Troubleshooting Interpretation

- Dead DataNodes indicate nodes that the NameNode currently
  considers unavailable.
- Decommissioning nodes are undergoing an administrative
  removal process.
- Missing blocks indicate unavailable block data.
- Block-location information helps identify where replicas
  are stored.
- Safemode status helps establish whether the NameNode
  currently permits filesystem modifications.

## Important Limitations

Diagnostic command output must be interpreted in the
context of the cluster's current state.

A dead DataNode report does not independently establish
hardware failure.

An fsck report identifies filesystem conditions but does
not automatically determine their root cause.

Commands that modify or delete filesystem data should
not be used as routine diagnostic operations.

## Search Keywords

HDFS commands, fsck, dfsadmin, dead DataNode,
block locations, missing blocks, filesystem report,
Safemode, block diagnostics, cluster health.
