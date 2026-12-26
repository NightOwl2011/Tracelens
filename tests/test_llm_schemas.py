
import pytest

from pydantic import ValidationError

from llm.schemas import IncidentReport


def test_normal_case():

    report = IncidentReport(
        summary="No significant anomaly was detected.",
        evidence_assessment="sufficient",
        evidence=[
            {"evidence_id": "detector.baseline"},
            {"evidence_id": "detector.isolation_forest"},
        ],
        possible_causes=[],
        suggested_checks=[],
        uncertainty=(
            "The conclusion applies only to the "
            "analyzed sample."
        ),
    )

    assert report.evidence_assessment == "sufficient"
    assert report.possible_causes == []


def test_anomalous_case():

    report = IncidentReport(
        summary="Both detectors flagged the block as anomalous.",
        evidence_assessment="sufficient",
        evidence=[
            {"evidence_id": "detector.baseline"},
            {"evidence_id": "detector.isolation_forest"},
            {"evidence_id": "log.105"},
        ],
        possible_causes=[
            {
                "hypothesis": "Unusual DataNode activity.",
                "reasoning": (
                    "The selected log entry shows an "
                    "unusual event requiring investigation."
                ),
                "supporting_evidence_ids": ["log.105"],
            }
        ],
        suggested_checks=[
            {
                "check": "Inspect the DataNode logs.",
                "purpose": "Investigate the unusual event.",
                "related_evidence_ids": ["log.105"],
            }
        ],
        uncertainty="The underlying root cause is not confirmed.",
    )

    assert report.evidence_assessment == "sufficient"
    assert len(report.possible_causes) == 1


def test_insufficient_evidence_case():

    report = IncidentReport(
        summary="An anomaly was detected, but its cause "
                "cannot be determined.",
        evidence_assessment="insufficient",
        evidence=[],
        possible_causes=[],
        suggested_checks=[
            {
                "check": "Inspect original HDFS logs.",
                "purpose": "Collect additional evidence.",
                "related_evidence_ids": [],
            }
        ],
        uncertainty="No supporting log evidence is available.",
    )

    assert report.possible_causes == []
    assert report.evidence_assessment == "insufficient"


def test_rejects_unknown_evidence_reference():

    with pytest.raises(ValidationError):

        IncidentReport(
            summary="An anomaly was detected.",
            evidence_assessment="sufficient",
            evidence=[
                {"evidence_id": "detector.baseline"}
            ],
            possible_causes=[
                {
                    "hypothesis": "Possible unusual activity.",
                    "reasoning": "Requires further investigation.",
                    "supporting_evidence_ids": ["log.999"],
                }
            ],
            suggested_checks=[],
            uncertainty="Root cause is not confirmed.",
        )


def test_insufficient_evidence_cannot_have_causes():

    with pytest.raises(ValidationError):

        IncidentReport(
            summary="Evidence is insufficient.",
            evidence_assessment="insufficient",
            evidence=[],
            possible_causes=[
                {
                    "hypothesis": "Some possible issue.",
                    "reasoning": "Speculative explanation.",
                    "supporting_evidence_ids": [],
                }
            ],
            suggested_checks=[],
            uncertainty="There is insufficient evidence.",
        )


def test_sufficient_evidence_requires_citation():

    with pytest.raises(ValidationError):

        IncidentReport(
            summary="An anomaly was detected.",
            evidence_assessment="sufficient",
            evidence=[],
            possible_causes=[],
            suggested_checks=[],
            uncertainty="No evidence citations were provided.",
        )
