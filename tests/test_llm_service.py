
import pytest

import llm.service as service

from llm.client import LLMResponseError
from llm.schemas import IncidentReport


class FakeLLMClient:

    def __init__(self, report=None, error=None):
        self.last_kwargs = None
        self.report = report
        self.error = error
        self.calls = 0

    def generate_structured_output(self, **kwargs):
        self.last_kwargs = kwargs
        self.calls += 1

        assert kwargs["output_schema"] is IncidentReport

        if self.error:
            raise self.error

        return self.report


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
        },
    }


def sample_log():

    return [{
        "line_number": 105,
        "timestamp": "2008-11-09T20:35:18",
        "level": "ERROR",
        "component": "DataNode",
        "message": "Example error for blk_123",
    }]


def make_report(
    assessment="sufficient",
    include_log=True,
    possible_causes=None,
):

    evidence = [
        {"evidence_id": "detector.statistical_baseline"}
    ]

    if include_log:
        evidence.append(
            {"evidence_id": "log.105"}
        )

    return IncidentReport(
        summary="The supplied evidence was reviewed.",
        evidence_assessment=assessment,
        evidence=evidence,
        possible_causes=possible_causes or [],
        suggested_checks=[],
        uncertainty="Root cause has not been confirmed.",
    )


def test_normal_case():

    incident = sample_incident()

    incident["statistical_prediction"] = "Normal"
    incident["isolation_forest_prediction"] = "Normal"

    report = make_report(
        assessment="sufficient"
    )

    client = FakeLLMClient(report=report)

    result = service.generate_incident_report(
        incident,
        sample_log(),
        client,
    )

    assert isinstance(result, IncidentReport)
    assert result.summary == report.summary


def test_anomalous_case():

    cause = {
        "hypothesis": "Possible DataNode issue.",
        "reasoning": "An unusual log event requires investigation.",
        "supporting_evidence_ids": ["log.105"],
    }

    report = make_report(
        assessment="sufficient",
        possible_causes=[cause],
    )

    client = FakeLLMClient(report=report)

    result = service.generate_incident_report(
        sample_incident(),
        sample_log(),
        client,
    )

    assert len(result.possible_causes) == 1
    assert result.possible_causes[0].hypothesis == (
        "Possible DataNode issue."
    )


def test_insufficient_evidence_case():

    report = make_report(
        assessment="insufficient",
        include_log=False,
    )

    client = FakeLLMClient(report=report)

    result = service.generate_incident_report(
        sample_incident(),
        [],
        client,
    )

    assert result.evidence_assessment == "insufficient"
    assert result.possible_causes == []


def test_rejects_fabricated_evidence_reference():

    report = IncidentReport(
        summary="A possible anomaly was detected.",
        evidence_assessment="sufficient",
        evidence=[
            {"evidence_id": "log.999"}
        ],
        possible_causes=[],
        suggested_checks=[],
        uncertainty="The cause is not confirmed.",
    )

    client = FakeLLMClient(report=report)

    with pytest.raises(LLMResponseError):

        service.generate_incident_report(
            sample_incident(),
            sample_log(),
            client,
        )


def test_no_log_evidence_requires_abstention():

    report = make_report(
        assessment="limited",
        include_log=False,
    )

    client = FakeLLMClient(report=report)

    with pytest.raises(LLMResponseError):

        service.generate_incident_report(
            sample_incident(),
            [],
            client,
        )


def test_reports_for_run_scans_logs_once(
    monkeypatch,
):

    incident = sample_incident()

    report = make_report()

    client = FakeLLMClient(report=report)

    extraction_calls = []
    database_updates = []

    monkeypatch.setattr(
        service,
        "run_exists",
        lambda run_id: True,
    )

    monkeypatch.setattr(
        service,
        "list_incidents",
        lambda run_id=None: [incident],
    )

    def fake_extractor(**kwargs):

        extraction_calls.append(kwargs)

        return {
            "blk_123": sample_log()
        }

    monkeypatch.setattr(
        service,
        "extract_block_evidence",
        fake_extractor,
    )

    monkeypatch.setattr(
        service,
        "update_incident_report",
        lambda incident_id, **kwargs:
            database_updates.append(
                (incident_id, kwargs)
            ),
    )

    results = service.generate_reports_for_run(
        run_id="run-001",
        llm_client=client,
        log_path="unused-test-path",
    )

    assert len(results) == 1

    assert results[0]["status"] == "generated"

    assert len(extraction_calls) == 1

    assert len(database_updates) == 1

    assert database_updates[0][1]["status"] == "generated"


def test_unknown_run_is_rejected(monkeypatch):

    monkeypatch.setattr(
        service,
        "run_exists",
        lambda run_id: False,
    )

    client = FakeLLMClient()

    with pytest.raises(LookupError):

        service.generate_reports_for_run(
            "unknown-run",
            client,
        )

    assert client.calls == 0
def sample_retrieved_passages():

    return [
        {
            "chunk_id": "hdfs_chunk_001",

            "document": (
                "Missing heartbeat messages may indicate "
                "communication loss or an unavailable DataNode."
            ),

            "metadata": {
                "source_id": "hdfs_architecture_3_5_0",
                "title": "Apache Hadoop HDFS Architecture",
                "section": "DataNode Heartbeats",
                "url": "https://hadoop.apache.org/docs/r3.5.0/",
                "attribution": "Apache Hadoop documentation",
            },

            "distance": 0.20,
            "similarity": 0.80,
        }
    ]


def test_enriches_and_validates_source_references():

    source_id = "source.hdfs_chunk_001"

    report = IncidentReport(
        summary="A DataNode heartbeat anomaly was observed.",
        evidence_assessment="sufficient",

        evidence=[
            {"evidence_id": "log.105"}
        ],

        source_references=[
            {
                "source_reference_id": source_id,
                "title": "Invented title",
                "section": "Invented section",
                "url": "https://example.invalid/",
            }
        ],

        possible_causes=[
            {
                "hypothesis": "Possible DataNode communication issue.",
                "reasoning": (
                    "The original log contains a missing heartbeat "
                    "observation."
                ),
                "supporting_evidence_ids": ["log.105"],
                "supporting_source_reference_ids": [source_id],
            }
        ],

        suggested_checks=[
            {
                "check": "Inspect DataNode heartbeat connectivity.",
                "purpose": "Check communication with the NameNode.",
                "related_evidence_ids": ["log.105"],
                "related_source_reference_ids": [source_id],
            }
        ],

        uncertainty="The actual root cause is not confirmed.",
    )

    client = FakeLLMClient(report=report)

    result = service.generate_incident_report(
        incident=sample_incident(),
        log_evidence=sample_log(),
        llm_client=client,
        question="Investigate the missing DataNode heartbeat.",
        retrieved_passages=sample_retrieved_passages(),
    )

    # Verify actual ChromaDB metadata replaced model-generated values.
    source = result.source_references[0]

    assert source.source_reference_id == source_id

    assert source.title == "Apache Hadoop HDFS Architecture"

    assert source.section == "DataNode Heartbeats"

    assert source.url == "https://hadoop.apache.org/docs/r3.5.0/"

    # Verify source references remain attached to the explanation.
    assert (
        result.possible_causes[0].supporting_source_reference_ids
        == [source_id]
    )

    assert (
        result.suggested_checks[0].related_source_reference_ids
        == [source_id]
    )

    # Verify the LLM received the investigation question and RAG context.
    assert (
        "Investigate the missing DataNode heartbeat."
        in client.last_kwargs["prompt"]
    )

    assert (
        "Missing heartbeat messages"
        in client.last_kwargs["prompt"]
    )


def test_rejects_fabricated_source_reference():

    report = IncidentReport(
        summary="A possible anomaly was detected.",
        evidence_assessment="sufficient",

        evidence=[
            {"evidence_id": "log.105"}
        ],

        source_references=[
            {
                "source_reference_id": "source.not_retrieved"
            }
        ],

        possible_causes=[],
        suggested_checks=[],

        uncertainty="The root cause is not confirmed.",
    )

    client = FakeLLMClient(report=report)

    with pytest.raises(LLMResponseError):

        service.generate_incident_report(
            incident=sample_incident(),
            log_evidence=sample_log(),
            llm_client=client,
            retrieved_passages=sample_retrieved_passages(),
        )

def test_reports_for_run_reuses_rag_resources_once(
    monkeypatch,
):

    incident_one = sample_incident()

    incident_two = sample_incident().copy()
    incident_two["incident_id"] = "incident-002"

    incidents = [
        incident_one,
        incident_two,
    ]

    report = make_report()

    client = FakeLLMClient(report=report)

    loader_calls = []
    retrieval_calls = []
    database_updates = []

    fake_model = object()
    fake_chroma_client = object()
    fake_collection = object()

    monkeypatch.setattr(
        service,
        "run_exists",
        lambda run_id: True,
    )

    monkeypatch.setattr(
        service,
        "list_incidents",
        lambda run_id=None: incidents,
    )

    monkeypatch.setattr(
        service,
        "extract_block_evidence",
        lambda **kwargs: {
            "blk_123": sample_log()
        },
    )

    monkeypatch.setattr(
        service,
        "update_incident_report",
        lambda incident_id, **kwargs:
            database_updates.append(
                (incident_id, kwargs)
            ),
    )

    def fake_loader():

        loader_calls.append(True)

        return (
            fake_model,
            fake_chroma_client,
            fake_collection,
        )

    def fake_retriever(
        incident,
        log_evidence,
        model,
        collection,
    ):

        retrieval_calls.append({
            "incident_id": incident["incident_id"],
            "model": model,
            "collection": collection,
        })

        return {
            "query": (
                f"Investigate incident "
                f"{incident['incident_id']}"
            ),

            "passages": sample_retrieved_passages(),
        }

    results = service.generate_reports_for_run(
        run_id="run-001",
        llm_client=client,
        log_path="unused-test-path",
        retrieval_resources_loader=fake_loader,
        incident_retriever=fake_retriever,
    )

    # Two incidents produced two reports.
    assert len(results) == 2

    assert all(
        result["status"] == "generated"
        for result in results
    )

    # Model and ChromaDB resources loaded only once.
    assert len(loader_calls) == 1

    # Retrieval executed independently for each incident.
    assert len(retrieval_calls) == 2

    assert all(
        call["model"] is fake_model
        for call in retrieval_calls
    )

    assert all(
        call["collection"] is fake_collection
        for call in retrieval_calls
    )

    # Two LLM calls and two persisted reports.
    assert client.calls == 2

    assert len(database_updates) == 2

    # The retrieved context reached the LLM.
    assert "Missing heartbeat messages" in (
        client.last_kwargs["prompt"]
    )
def test_pending_only_resume_skips_generated_reports(
    monkeypatch,
):

    pending = sample_incident()
    pending["report_status"] = "pending"

    generated = sample_incident()
    generated["incident_id"] = "incident-already-generated"
    generated["report_status"] = "generated"

    monkeypatch.setattr(
        service,
        "run_exists",
        lambda run_id: True,
    )

    monkeypatch.setattr(
        service,
        "list_incidents",
        lambda run_id=None: [generated, pending],
    )

    monkeypatch.setattr(
        service,
        "extract_block_evidence",
        lambda **kwargs: {
            "blk_123": sample_log()
        },
    )

    updated_incidents = []

    monkeypatch.setattr(
        service,
        "update_incident_report",
        lambda incident_id, **kwargs:
            updated_incidents.append(incident_id),
    )

    client = FakeLLMClient(
        report=make_report()
    )

    results = service.generate_reports_for_run(
        run_id="run-001",
        llm_client=client,
        log_path="unused-test-path",
        report_statuses=("pending",),
    )

    assert len(results) == 1

    assert results[0]["incident_id"] == "incident-001"

    assert client.calls == 1

    assert updated_incidents == ["incident-001"]