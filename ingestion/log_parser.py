
import re

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


# Expected HDFS log structure:
#
# DATE TIME PID LEVEL COMPONENT: MESSAGE

HDFS_LOG_PATTERN = re.compile(
    r"^(?P<date>\d{6})\s+"
    r"(?P<time>\d{6})\s+"
    r"(?P<pid>\d+)\s+"
    r"(?P<level>[A-Z]+)\s+"
    r"(?P<component>[^:]+):\s?(?P<message>.*)$"
)

# An HDFS block ID may contain a negative or positive number.
BLOCK_ID_PATTERN = re.compile(r"\bblk_-?\d+\b")


@dataclass(frozen=True)
class LogEntry:
    """One successfully parsed HDFS log entry."""

    line_number: int
    timestamp: datetime
    pid: int
    level: str
    component: str
    message: str
    block_ids: tuple
    raw_line: str


@dataclass(frozen=True)
class ParseIssue:
    """An HDFS line that could not be parsed."""

    line_number: int
    raw_line: str
    reason: str


class HDFSLogParser:

    def parse_line(self, raw_line: str, line_number: int):
        """Parse one raw HDFS log line."""

        line = raw_line.rstrip("\r\n")

        if not line.strip():
            return None, ParseIssue(
                line_number,
                line,
                "Empty log line"
            )

        match = HDFS_LOG_PATTERN.match(line)

        if not match:
            return None, ParseIssue(
                line_number,
                line,
                "Does not match expected HDFS log structure"
            )

        fields = match.groupdict()

        # Reject missing or whitespace-only components.
        if not fields["component"].strip():
            return None, ParseIssue(
                line_number,
                line,
                "Missing log component"
            )

        if not fields["message"].strip():
            return None, ParseIssue(
                line_number,
                line,
                "Missing log message"
            )

        # Convert timestamp into a Python datetime object.
        try:
            timestamp = datetime.strptime(
                fields["date"] + " " + fields["time"],
                "%y%m%d %H%M%S"
            )

        except ValueError:
            return None, ParseIssue(
                line_number,
                line,
                "Invalid date or time"
            )

        block_ids = tuple(
            dict.fromkeys(
                BLOCK_ID_PATTERN.findall(fields["message"])
            )
        )

        entry = LogEntry(
            line_number=line_number,
            timestamp=timestamp,
            pid=int(fields["pid"]),
            level=fields["level"],
            component=fields["component"].strip(),
            message=fields["message"],
            block_ids=block_ids,
            raw_line=line
        )

        return entry, None

    def iter_file(self, file_path, limit=None):
        """
        Process an HDFS log file line by line.

        Validates the input file before reading.
        Does not load the entire file into memory.
        """

        path = Path(file_path)

        # Check whether the path exists.
        if not path.exists():
            raise FileNotFoundError(
                f"HDFS log file not found: {path}"
            )

        # Reject directories and other non-file paths.
        if not path.is_file():
            raise ValueError(
                f"Log path must point to a regular file: {path}"
            )

        # Accept only .log files.
        if path.suffix.lower() != ".log":
            raise ValueError(
                f"Unsupported file type: {path.suffix}. "
                "Expected a .log file."
            )

        # Reject zero-byte files.
        if path.stat().st_size == 0:
            raise ValueError(
                f"HDFS log file is empty: {path}"
            )

        # Validate the optional line limit.
        if limit is not None and (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 1
        ):
            raise ValueError(
                "limit must be a positive integer."
            )

        # Stream the file instead of loading it entirely.
        with path.open(
            "r",
            encoding="utf-8",
            errors="replace"
        ) as file:

            for line_number, raw_line in enumerate(file, start=1):

                if limit is not None and line_number > limit:
                    break

                yield self.parse_line(raw_line, line_number)


def main():

    project_root = Path(__file__).resolve().parents[1]

    log_file = (
        project_root
        / "data"
        / "raw"
        / "HDFS_v1"
        / "HDFS.log"
    )

    parser = HDFSLogParser()

    total = 0
    valid = 0
    malformed = 0
    with_block_id = 0
    without_block_id = 0

    level_counts = {}

    print("========== TRACELENS HDFS PARSER ==========")
    print("File:", log_file)
    print("Inspecting first 1000 lines...\n")

    for entry, issue in parser.iter_file(log_file, limit=1000):

        total += 1

        if issue is not None:
            malformed += 1
            continue

        valid += 1

        level_counts[entry.level] = (
            level_counts.get(entry.level, 0) + 1
        )

        if entry.block_ids:
            with_block_id += 1
        else:
            without_block_id += 1

    print("Lines inspected:", total)
    print("Valid entries:", valid)
    print("Malformed entries:", malformed)
    print("Entries with block IDs:", with_block_id)
    print("Entries without block IDs:", without_block_id)

    print("\nLog level distribution:")

    for level, count in sorted(level_counts.items()):
        print(f"{level}: {count}")

    print("\n========== PARSING COMPLETE ==========")


if __name__ == "__main__":
    main()
