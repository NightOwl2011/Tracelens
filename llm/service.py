
import logging

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from database.repository import (
    list_incidents,
    run_exists,
    update_incident_report,
)

from ingestion.evidence_extractor import (
    DEFAULT_LOG_PATH,
    extract_block_evidence,
)

from llm.client import (
    LLMResponseError,
    StructuredLLMClient,
)

from llm.prompts import (
    SYSTEM_INSTRUCTION,
    build_incident_prompt,
)

from llm.schemas import IncidentReport


logger = logging.getLogger(__name__)


def generate_incident_report(
    incident: Mapping[str, Any],
    log_evidence: Sequence[Mapping[str, Any]],
    llm_client: StructuredLLMClient,
) -> IncidentReport:
    """
    Generate and validate one incident report.

    This function does not access SQLite.
    """

    prompt, allowed_evidence_ids = build_incident_prompt(
        incident,
        log_evidence,
    )

    report = llm_client.generate_structured_output(
        system_instruction=SYSTEM_INSTRUCTION,
        prompt=prompt,
        output_schema=IncidentReport,
    )

    if not isinstance(report, IncidentReport):
        raise LLMResponseError(
            "LLM client returned an invalid report type."
        )

    # Validate citations against the original evidence.
    reported_evidence_ids = {
        item.evidence_id
        for item in report.evidence
    }

    unknown_ids = (
        reported_evidence_ids - allowed_evidence_ids
    )

    if unknown_ids:
        raise LLMResponseError(
            "Report contains unsupported evidence references: "
            f"{sorted(unknown_ids)}"
        )

    log_evidence_ids = {
        evidence_id
        for evidence_id in allowed_evidence_ids
        if evidence_id.startswith("log.")
    }

    cited_log_ids = {
        evidence_id
        for evidence_id in reported_evidence_ids
        if evidence_id.startswith("log.")
    }

    # Without original HDFS log evidence, the model
    # must abstain from causal diagnosis.
    if not log_evidence_ids:

        if (
            report.evidence_assessment != "insufficient"
            or report.possible_causes
        ):
            raise LLMResponseError(
                "The report must classify an incident with "
                "no log evidence as insufficient."
            )

    # A sufficient assessment must cite at least
    # one actual HDFS log entry.
    if (
        report.evidence_assessment == "sufficient"
        and not cited_log_ids
    ):
        raise LLMResponseError(
            "Sufficient evidence requires a cited HDFS log entry."
        )

    return report


def _record_generation_failure(
    incident_id: str,
    exc: Exception,
) -> dict[str, Any]:
    """
    Store a failed report-generation attempt.

    The database error is allowed to propagate so that
    persistence failures are not silently hidden.
    """

    message = (
        f"{type(exc).__name__}: {exc}"
    )[:1000]

    update_incident_report(
        incident_id,
        status="failed",
        error_message=message,
    )

    logger.error(
        "Incident report generation failed for %s: %s",
        incident_id,
        message,
    )

    return {
        "incident_id": incident_id,
        "status": "failed",
        "error_message": message,
    }


def generate_reports_for_run(
    run_id: str,
    llm_client: StructuredLLMClient,
    log_path: str | Path = DEFAULT_LOG_PATH,
    max_lines_per_block: int = 5,
) -> list[dict[str, Any]]:
    """
    Generate and persist structured reports for all
    incidents belonging to one analysis run.

    The HDFS log is scanned once for all incident blocks.
    """

    if not run_exists(run_id):
        raise LookupError(
            f"Analysis run not found: {run_id}"
        )

    incidents = list_incidents(run_id=run_id)

    if not incidents:
        return []

    block_ids = list(dict.fromkeys(
        incident["block_id"]
        for incident in incidents
    ))

    # Extract evidence for all blocks in one scan.
    try:

        evidence_by_block = extract_block_evidence(
            block_ids=block_ids,
            log_path=log_path,
            max_lines_per_block=max_lines_per_block,
        )

    except Exception as exc:

        logger.exception(
            "Unable to extract HDFS evidence for run %s",
            run_id,
        )

        return [
            _record_generation_failure(
                incident["incident_id"],
                exc,
            )
            for incident in incidents
        ]

    results = []

    for incident in incidents:

        incident_id = incident["incident_id"]

        log_evidence = evidence_by_block.get(
            incident["block_id"],
            [],
        )

        try:

            report = generate_incident_report(
                incident=incident,
                log_evidence=log_evidence,
                llm_client=llm_client,
            )

            report_data = report.model_dump(
                mode="json"
            )

            # Persist only validated structured output.
            update_incident_report(
                incident_id,
                status="generated",
                report=report_data,
            )

            results.append({
                "incident_id": incident_id,
                "status": "generated",
                "report": report_data,
            })

        except Exception as exc:

            logger.exception(
                "Report generation failed for incident %s",
                incident_id,
            )

            results.append(
                _record_generation_failure(
                    incident_id,
                    exc,
                )
            )

    return results
