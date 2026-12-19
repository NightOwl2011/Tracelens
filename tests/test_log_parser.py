
import unittest
from datetime import datetime

from ingestion.log_parser import HDFSLogParser


class TestHDFSLogParser(unittest.TestCase):

    def setUp(self):
        self.parser = HDFSLogParser()

    def test_valid_hdfs_log(self):
        """A valid HDFS log should produce a structured entry."""

        line = (
            "081109 203518 143 INFO "
            "dfs.DataNode$DataXceiver: "
            "Receiving block blk_-1608999687919862906 "
            "src: /10.250.19.102:54106 "
            "dest: /10.250.19.102:50010"
        )

        entry, issue = self.parser.parse_line(line, 1)

        self.assertIsNone(issue)
        self.assertIsNotNone(entry)

        self.assertEqual(
            entry.timestamp,
            datetime(2008, 11, 9, 20, 35, 18)
        )

        self.assertEqual(entry.pid, 143)
        self.assertEqual(entry.level, "INFO")

        self.assertEqual(
            entry.component,
            "dfs.DataNode$DataXceiver"
        )

        self.assertEqual(
            entry.block_ids,
            ("blk_-1608999687919862906",)
        )

        self.assertIn("Receiving block", entry.message)

        # Original evidence must be preserved.
        self.assertEqual(entry.raw_line, line)

    def test_valid_log_without_block_id(self):
        """A valid log without a block ID should still be retained."""

        line = (
            "081109 203518 143 INFO "
            "dfs.FSNamesystem: Starting checkpoint"
        )

        entry, issue = self.parser.parse_line(line, 2)

        self.assertIsNone(issue)
        self.assertIsNotNone(entry)
        self.assertEqual(entry.block_ids, ())

    def test_multiple_block_ids(self):
        """The parser should identify multiple unique block IDs."""

        line = (
            "081109 203518 143 INFO "
            "dfs.DataNode: Moving block blk_123 to blk_-456"
        )

        entry, issue = self.parser.parse_line(line, 3)

        self.assertIsNone(issue)

        self.assertEqual(
            entry.block_ids,
            ("blk_123", "blk_-456")
        )

    def test_missing_message(self):
        """A log with no message should be rejected."""

        line = (
            "081109 203518 143 INFO "
            "dfs.DataNode$DataXceiver:"
        )

        entry, issue = self.parser.parse_line(line, 4)

        self.assertIsNone(entry)
        self.assertIsNotNone(issue)
        self.assertIn("Missing log message", issue.reason)

    def test_invalid_timestamp(self):
        """An invalid date or time should be rejected."""

        line = (
            "991332 256199 143 INFO "
            "dfs.DataNode: Test message"
        )

        entry, issue = self.parser.parse_line(line, 5)

        self.assertIsNone(entry)
        self.assertIsNotNone(issue)
        self.assertEqual(issue.reason, "Invalid date or time")

    def test_malformed_log(self):
        """A completely malformed line should be rejected."""

        line = "This is not a valid HDFS log entry"

        entry, issue = self.parser.parse_line(line, 6)

        self.assertIsNone(entry)
        self.assertIsNotNone(issue)


if __name__ == "__main__":
    unittest.main()
