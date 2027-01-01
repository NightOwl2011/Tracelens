
import logging

from collections.abc import Callable, Mapping, Sequence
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

def _enrich_source_references(
    report: IncidentReport,
    retrieved_passages: Sequence[Mapping[str, Any]],
) -> IncidentReport:
    """
    Validate LLM source references against retrieved passages.

    Always take title, section and URL from ChromaDB metadata,
    never from model-generated values.
    """

    available_sources = {}

    for hit in retrieved_passages:

        chunk_id = hit["chunk_id"]
        metadata = hit["metadata"]

        source_reference_id = f"source.{chunk_id}"

        available_sources[source_reference_id] = metadata

    reported_source_ids = {
        item.source_reference_id
        for item in report.source_references
    }

    # Include references used inside explanations and checks.
    nested_source_ids = set()

    for cause in report.possible_causes:

        nested_source_ids.update(
            cause.supporting_source_reference_ids
        )

    for check in report.suggested_checks:

        nested_source_ids.update(
            check.related_source_reference_ids
        )

    all_reported_ids = (
        reported_source_ids | nested_source_ids
    )

    unknown_ids = all_reported_ids - set(available_sources)

    if unknown_ids:
        raise LLMResponseError(
            "Report contains unsupported troubleshooting "
            f"source references: {sorted(unknown_ids)}"
        )

    # Replace model-supplied metadata with verified metadata.
    enriched_references = []

    for source_reference in report.source_references:

        source_id = source_reference.source_reference_id

        metadata = available_sources[source_id]

        enriched_references.append({
            "source_reference_id": source_id,
            "title": metadata["title"],
            "section": metadata["section"],
            "url": metadata["url"],
        })

    report_data = report.model_dump(mode="python")

    report_data["source_references"] = enriched_references

    # Revalidate the completed report.
    return IncidentReport.model_validate(report_data)

def generate_incident_report(
    incident: Mapping[str, Any],
    log_evidence: Sequence[Mapping[str, Any]],
    llm_client: StructuredLLMClient,
    *,
    question: str | None = None,
    retrieved_passages: Sequence[Mapping[str, Any]] = (),
) -> IncidentReport:
    """
    Generate and validate one RAG-powered incident report.

    This function does not access SQLite.
    """

    prompt, allowed_evidence_ids = build_incident_prompt(
        incident,
        log_evidence,
        question=question,
        retrieved_passages=retrieved_passages,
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

    # Validate citations against original log and detector evidence.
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

    # Without original HDFS log evidence, the model must abstain.
    if not log_evidence_ids:

        if (
            report.evidence_assessment != "insufficient"
            or report.possible_causes
        ):
            raise LLMResponseError(
                "The report must classify an incident with "
                "no log evidence as insufficient."
            )

    # Sufficient evidence requires an actual log citation.
    if (
        report.evidence_assessment == "sufficient"
        and not cited_log_ids
    ):
        raise LLMResponseError(
            "Sufficient evidence requires a cited HDFS log entry."
        )

    # Validate and enrich retrieved documentation references.
    report = _enrich_source_references(
        report=report,
        retrieved_passages=retrieved_passages,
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
    *,
    retrieval_resources_loader: Callable[
        [], tuple[Any, Any, Any]
    ] | None = None,
    incident_retriever: Callable[..., Mapping[str, Any]] | None = None,
    report_statuses: Sequence[str] | None = None,
) -> list[dict[str, Any]]:    
    """
    Generate and persist structured RAG-powered reports
    for all incidents belonging to one analysis run.

    The HDFS log is scanned once.
    Retrieval resources are loaded once.
    Each incident receives its own retrieval query.
    """

    if not run_exists(run_id):
        raise LookupError(
            f"Analysis run not found: {run_id}"
        )

    incidents = list_incidents(run_id=run_id)
        # Optionally select only reports in specified states.
    if report_statuses is not None:

        allowed_statuses = {
            "pending",
            "generated",
            "failed",
        }

        requested_statuses = set(report_statuses)

        invalid_statuses = (
            requested_statuses - allowed_statuses
        )

        if invalid_statuses:
            raise ValueError(
                f"Invalid report statuses: {invalid_statuses}"
            )

        if any(
            "report_status" not in incident
            for incident in incidents
        ):
            raise ValueError(
                "Incident repository must provide report_status."
            )

        incidents = [
            incident
            for incident in incidents
            if incident["report_status"] in requested_statuses
        ]
    if not incidents:
        return []

    if (
        retrieval_resources_loader is None
    ) != (
        incident_retriever is None
    ):
        raise ValueError(
            "Both retrieval_resources_loader and "
            "incident_retriever must be supplied together."
        )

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

    # Load retrieval resources once for the entire run.
    retrieval_resources = None

    if retrieval_resources_loader is not None:

        try:

            retrieval_resources = (
                retrieval_resources_loader()
            )

            if (
                not isinstance(retrieval_resources, tuple)
                or len(retrieval_resources) != 3
            ):
                raise ValueError(
                    "Retrieval loader must return "
                    "(model, client, collection)."
                )

            (
                retrieval_model,
                retrieval_client,
                retrieval_collection,
            ) = retrieval_resources

            # Retain the client reference for the run lifecycle.
            _ = retrieval_client

        except Exception as exc:

            logger.exception(
                "Unable to initialize RAG resources for run %s",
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

            question = None
            retrieved_passages = ()

            # Retrieve documentation separately for each incident.
            if retrieval_resources is not None:

                retrieval_result = incident_retriever(
                    incident=incident,
                    log_evidence=log_evidence,
                    model=retrieval_model,
                    collection=retrieval_collection,
                )

                if not isinstance(retrieval_result, Mapping):
                    raise ValueError(
                        "Incident retriever returned an invalid result."
                    )

                question = retrieval_result["query"]

                retrieved_passages = (
                    retrieval_result["passages"]
                )

            report = generate_incident_report(
                incident=incident,
                log_evidence=log_evidence,
                llm_client=llm_client,
                question=question,
                retrieved_passages=retrieved_passages,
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