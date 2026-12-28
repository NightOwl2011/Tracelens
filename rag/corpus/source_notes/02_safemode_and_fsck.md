
# HDFS Safemode and Filesystem Diagnostics

## Source Information

- Source ID: hdfs_user_guide_3_5_0
- Source: Apache Hadoop HDFS Users Guide
- Organization: Apache Software Foundation
- Version: 3.5.0
- URL: https://hadoop.apache.org/docs/r3.5.0/hadoop-project-dist/hadoop-hdfs/HdfsUserGuide.html
- Sections: Safemode, fsck
- Attribution: Apache Software Foundation, Apache Hadoop documentation.
- Accessed: 2026-12-28

## Safemode

During startup, the NameNode loads filesystem metadata from
the fsimage and edits log.

It waits for DataNodes to report their blocks before proceeding
with normal operation.

During this period, the NameNode remains in Safemode.

Safemode is essentially a read-only state in which HDFS does
not allow modifications to the filesystem or blocks.

The NameNode normally leaves Safemode automatically after
DataNodes report that most filesystem blocks are available.

Administrators can also explicitly enter or leave Safemode
using the HDFS dfsadmin command.

## Filesystem Diagnostics with fsck

HDFS provides the fsck command to identify filesystem
inconsistencies.

It can report:

- Missing blocks.
- Under-replicated blocks.
- Other filesystem inconsistencies.

The command can inspect the entire filesystem or a specified
path.

By default, fsck ignores open files but provides an option
to include them.

Important: HDFS fsck reports detected problems but does not
automatically repair them.

The NameNode normally handles most recoverable failures
automatically.

## Diagnostic Commands

Check Safemode status:

    hdfs dfsadmin -safemode get

Check filesystem health:

    hdfs fsck /

Inspect a particular filesystem path:

    hdfs fsck /path/to/directory

## Troubleshooting Interpretation

- Persistent Safemode may warrant investigating DataNode
  availability and block-report status.
- Missing blocks indicate that expected block data is
  unavailable.
- Under-replicated blocks indicate that the available
  replication count is below the desired level.
- fsck output can help identify affected files and blocks.

These observations alone do not establish the root cause.

## Important Limitations

Safemode during NameNode startup is normal behaviour.

Under-replication does not necessarily mean data loss.

fsck is a diagnostic tool, not a general-purpose repair tool.

Further investigation may be required to identify the
underlying storage or cluster problem.

## Search Keywords

HDFS, Safemode, NameNode startup, fsck, missing blocks,
under-replicated blocks, filesystem inconsistency,
block reports, DataNode availability.
