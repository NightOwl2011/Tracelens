
import pytest

import llm.service as service

from llm.client import LLMResponseError
from llm.schemas import IncidentReport


class FakeLLMClient:

    def __init__(self, report=None, error=None):

        self.report = report
        self.error = error
        self.calls = 0

    def generate_structured_output(self, **kwargs):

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
