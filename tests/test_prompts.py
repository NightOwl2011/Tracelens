
import json

from llm.prompts import (
    SYSTEM_INSTRUCTION,
    build_incident_prompt,
)


def sample_incident():

    return {
        "incident_id": "incident-001",
        "run_id": "run-001",
        "block_id": "blk_123",
        "statistical_prediction": "Anomaly",
        "statistical_rule_count": 2,
        "isolation_forest_prediction": "Anomaly",
        "anomaly_score": 0.73,
        "decision_function": -0.11,
        "features": {
            "trace_length": 2,
            "unique_event_count": 2,
            "E5": 1,
        },
    }


def test_builds_detector_evidence():

    prompt, evidence_ids = build_incident_prompt(
        sample_incident(),
        [],
    )

    assert "detector.statistical_baseline" in evidence_ids
    assert "detector.isolation_forest" in evidence_ids
    assert "features.block_summary" in evidence_ids

    assert "Anomaly" in prompt


def test_includes_selected_log_evidence():

    log_entries = [
        {
            "line_number": 105,
            "timestamp": "2008-11-09T20:35:18",
            "level": "ERROR",
            "component": "DataNode",
            "message": "Example HDFS error for blk_123",
        }
    ]

    prompt, evidence_ids = build_incident_prompt(
        sample_incident(),
        log_entries,
    )

    assert "log.105" in evidence_ids
    assert "Example HDFS error" in prompt


def test_limits_log_evidence_to_five_entries():

    entries = [
        {
            "line_number": number,
            "message": f"Log entry {number}",
        }
        for number in range(10)
    ]

    _, evidence_ids = build_incident_prompt(
        sample_incident(),
        entries,
    )

    log_ids = [
        evidence_id
        for evidence_id in evidence_ids
        if evidence_id.startswith("log.")
    ]

    assert len(log_ids) == 5


def test_missing_log_evidence_is_handled():

    prompt, evidence_ids = build_incident_prompt(
        sample_incident(),
        [],
    )

    data = json.loads(
        prompt.split("\n\n", 2)[-1]
    )

    assert not any(
        item["type"] == "hdfs_log_entry"
        for item in data["evidence_catalog"]
    )

    assert (
        data["investigation_requirements"][
            "insufficient_evidence_rule"
        ]
    )


def test_system_instruction_requires_grounding():

    assert "Never invent log entries" in SYSTEM_INSTRUCTION
    assert "root cause" in SYSTEM_INSTRUCTION.lower()
    assert "untrusted data" in SYSTEM_INSTRUCTION
