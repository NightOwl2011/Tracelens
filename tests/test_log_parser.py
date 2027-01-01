import unittest

from datetime import datetime
from pathlib import Path
import tempfile

from ingestion.log_parser import HDFSLogParser


class TestHDFSLogParser(unittest.TestCase):

    def setUp(self):
        self.parser = HDFSLogParser()

    def test_valid_hdfs_log(self):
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
        self.assertEqual(entry.raw_line, line)

    def test_valid_log_without_block_id(self):
        line = (
            "081109 203518 143 INFO "
            "dfs.FSNamesystem: Starting checkpoint"
        )

        entry, issue = self.parser.parse_line(line, 2)

        self.assertIsNone(issue)
        self.assertIsNotNone(entry)
        self.assertEqual(entry.block_ids, ())

    def test_multiple_block_ids(self):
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
        line = (
            "081109 203518 143 INFO "
            "dfs.DataNode$DataXceiver:"
        )

        entry, issue = self.parser.parse_line(line, 4)

        self.assertIsNone(entry)
        self.assertIsNotNone(issue)
        self.assertIn("Missing log message", issue.reason)

    def test_invalid_timestamp(self):
        line = (
            "991332 256199 143 INFO "
            "dfs.DataNode: Test message"
        )

        entry, issue = self.parser.parse_line(line, 5)

        self.assertIsNone(entry)
        self.assertIsNotNone(issue)
        self.assertEqual(issue.reason, "Invalid date or time")

    def test_malformed_log(self):
        line = "This is not a valid HDFS log entry"

        entry, issue = self.parser.parse_line(line, 6)

        self.assertIsNone(entry)
        self.assertIsNotNone(issue)

    def test_missing_component(self):
        line = (
            "081109 203518 143 INFO  : "
            "Receiving block blk_123"
        )

        entry, issue = self.parser.parse_line(line, 7)

        self.assertIsNone(entry)
        self.assertIsNotNone(issue)

        self.assertEqual(
            issue.reason,
            "Missing log component"
        )

    def test_missing_log_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / "missing.log"

            with self.assertRaises(FileNotFoundError):
                list(self.parser.iter_file(path))

    def test_unsupported_file_extension(self):
        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / "logs.txt"

            path.write_text(
                "Sample log content",
                encoding="utf-8"
            )

            with self.assertRaisesRegex(
                ValueError,
                "Unsupported file type"
            ):
                list(self.parser.iter_file(path))

    def test_empty_log_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / "empty.log"

            path.write_text(
                "",
                encoding="utf-8"
            )

            with self.assertRaisesRegex(
                ValueError,
                "HDFS log file is empty"
            ):
                list(self.parser.iter_file(path))

    def test_directory_instead_of_log_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / "logs.log"
            path.mkdir()

            with self.assertRaisesRegex(
                ValueError,
                "regular file"
            ):
                list(self.parser.iter_file(path))


if __name__ == "__main__":
    unittest.main()