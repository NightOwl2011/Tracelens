import json
import pytest

from llm.prompts import (
    SYSTEM_INSTRUCTION,
    build_incident_prompt,
)


# --------------------------------------------------
# Test fixtures / sample data
# --------------------------------------------------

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


def sample_retrieved_passages():

    return [
        {
            "chunk_id": "hdfs_architecture_3_5_0_chunk_001",

            "document": (
                "Missing heartbeat messages may indicate "
                "communication loss or an unavailable DataNode."
            ),

            "metadata": {
                "source_id": "hdfs_architecture_3_5_0",

                "title": "Apache Hadoop HDFS Architecture",

                "section": "Troubleshooting Interpretation",

                "url": (
                    "https://hadoop.apache.org/docs/r3.5.0/"
                    "hadoop-project-dist/hadoop-hdfs/HdfsDesign.html"
                ),

                "attribution": "Apache Hadoop documentation",
            },

            "distance": 0.2375,
            "similarity": 0.7625,
        }
    ]


# --------------------------------------------------
# Original Day 8 tests
# --------------------------------------------------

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


# --------------------------------------------------
# New Day 11 RAG prompt tests
# --------------------------------------------------

def test_rag_prompt_includes_question_and_sources():

    log_entries = [
        {
            "line_number": 105,
            "timestamp": "2008-11-09T20:35:18",
            "level": "ERROR",
            "component": "DataNode",
            "message": "Missing heartbeat response.",
        }
    ]

    prompt, evidence_ids = build_incident_prompt(
        incident=sample_incident(),
        log_evidence=log_entries,
        question=(
            "Why might the DataNode heartbeat be missing?"
        ),
        retrieved_passages=sample_retrieved_passages(),
    )

    data = json.loads(
        prompt.split("\n\n", 2)[-1]
    )

    assert (
        data["question"]
        == "Why might the DataNode heartbeat be missing?"
    )

    assert "log.105" in evidence_ids

    passages = data["retrieved_troubleshooting_passages"]

    assert len(passages) == 1

    passage = passages[0]

    assert (
        passage["title"]
        == "Apache Hadoop HDFS Architecture"
    )

    assert (
        passage["section"]
        == "Troubleshooting Interpretation"
    )

    assert (
        passage["source_reference_id"]
        == "source.hdfs_architecture_3_5_0_chunk_001"
    )

    assert "Missing heartbeat messages" in passage["passage"]

    assert (
        "source.hdfs_architecture_3_5_0_chunk_001"
        in data["source_reference_ids_allowed"]
    )


def test_rag_prompt_limits_retrieved_passages():

    passages = []

    for index in range(7):

        passage = sample_retrieved_passages()[0].copy()

        passage["chunk_id"] = f"test_chunk_{index}"

        passages.append(passage)

    prompt, _ = build_incident_prompt(
        incident=sample_incident(),
        log_evidence=[],
        retrieved_passages=passages,
    )

    data = json.loads(
        prompt.split("\n\n", 2)[-1]
    )

    assert len(
        data["retrieved_troubleshooting_passages"]
    ) == 5


def test_rag_prompt_rejects_missing_source_metadata():

    passage = sample_retrieved_passages()[0].copy()

    passage["metadata"] = passage["metadata"].copy()

    del passage["metadata"]["title"]

    with pytest.raises(ValueError):

        build_incident_prompt(
            incident=sample_incident(),
            log_evidence=[],
            retrieved_passages=[passage],
        )


def test_rag_prompt_rejects_empty_question():

    with pytest.raises(ValueError):

        build_incident_prompt(
            incident=sample_incident(),
            log_evidence=[],
            question="   ",
        )
def test_rag_prompt_handles_empty_retrieval_results():

    prompt, evidence_ids = build_incident_prompt(
        incident=sample_incident(),
        log_evidence=[],
        retrieved_passages=[],
    )

    data = json.loads(
        prompt.split("\n\n", 2)[-1]
    )

    assert data["retrieved_troubleshooting_passages"] == []

    assert data["source_reference_ids_allowed"] == []

    assert (
        data["investigation_requirements"]
        ["retrieval_availability_rule"]
    )

    assert evidence_ids == {
        "detector.statistical_baseline",
        "detector.isolation_forest",
        "features.block_summary",
    }