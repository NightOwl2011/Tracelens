
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ingestion.log_parser import HDFSLogParser


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_LOG_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "HDFS_v1"
    / "HDFS.log"
)


def extract_block_evidence(
    block_ids: Iterable[str],
    log_path: str | Path = DEFAULT_LOG_PATH,
    max_lines_per_block: int = 5,
    max_message_chars: int = 1000,
) -> dict[str, list[dict[str, Any]]]:
    """
    Extract a limited number of original HDFS log entries
    associated with selected block IDs.

    The source file is streamed line by line.
    It is never loaded entirely into memory.

    Multiple block IDs are processed in one file scan.
    """

    if max_lines_per_block <= 0:
        raise ValueError(
            "max_lines_per_block must be positive."
        )

    if max_message_chars <= 0:
        raise ValueError(
            "max_message_chars must be positive."
        )

    requested_ids = list(dict.fromkeys(block_ids))

    evidence = {
        block_id: []
        for block_id in requested_ids
    }

    remaining_ids = set(requested_ids)

    if not remaining_ids:
        return evidence

    source_path = Path(log_path)

    if not source_path.is_file():
        raise FileNotFoundError(
            f"HDFS log file not found: {source_path}"
        )

    parser = HDFSLogParser()

    for entry, issue in parser.iter_file(source_path):

        if issue is not None:
            continue

        matched_ids = remaining_ids.intersection(
            entry.block_ids
        )

        if not matched_ids:
            continue

        for block_id in matched_ids:

            evidence[block_id].append({
                "block_id": block_id,
                "line_number": entry.line_number,
                "timestamp": entry.timestamp.isoformat(),
                "level": entry.level,
                "component": entry.component,
                "message": entry.message[:max_message_chars],
            })

            if (
                len(evidence[block_id])
                >= max_lines_per_block
            ):
                remaining_ids.remove(block_id)

        # Stop early when every requested block
        # has sufficient supporting evidence.
        if not remaining_ids:
            break

    return evidence
