
from ingestion.evidence_extractor import extract_block_evidence


def test_extracts_matching_block_evidence(tmp_path):

    log_file = tmp_path / "HDFS.log"

    log_file.write_text(
        "081109 203518 123 INFO DataNode: Received blk_123\n"
        "081109 203519 123 ERROR DataNode: Failed blk_456\n"
        "081109 203520 123 WARN DataNode: Retry blk_123\n",
        encoding="utf-8",
    )

    result = extract_block_evidence(
        block_ids=["blk_123"],
        log_path=log_file,
    )

    assert len(result["blk_123"]) == 2

    assert (
        result["blk_123"][0]["block_id"]
        == "blk_123"
    )

    assert (
        result["blk_123"][0]["level"]
        == "INFO"
    )


def test_returns_empty_for_missing_block(tmp_path):

    log_file = tmp_path / "HDFS.log"

    log_file.write_text(
        "081109 203518 123 INFO DataNode: Received blk_123\n",
        encoding="utf-8",
    )

    result = extract_block_evidence(
        block_ids=["blk_999"],
        log_path=log_file,
    )

    assert result["blk_999"] == []


def test_limits_evidence_per_block(tmp_path):

    log_file = tmp_path / "HDFS.log"

    log_file.write_text(
        "081109 203518 123 INFO DataNode: Received blk_123\n"
        "081109 203519 123 WARN DataNode: Retry blk_123\n"
        "081109 203520 123 ERROR DataNode: Failed blk_123\n",
        encoding="utf-8",
    )

    result = extract_block_evidence(
        block_ids=["blk_123"],
        log_path=log_file,
        max_lines_per_block=2,
    )

    assert len(result["blk_123"]) == 2
