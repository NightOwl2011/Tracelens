
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from llm.config import load_llm_settings
from llm.factory import create_llm_client
from llm.service import (
    DEFAULT_LOG_PATH,
    generate_reports_for_run,
)


def load_retrieval_resources():
    """
    Lazily load the existing embedding model and local
    persistent ChromaDB collection.
    """

    from rag.query_vector_store import (
        load_retrieval_resources as loader,
    )

    return loader()


def retrieve_for_incident(
    incident: Mapping[str, Any],
    log_evidence: Sequence[Mapping[str, Any]],
    model: Any,
    collection: Any,
) -> dict[str, Any]:
    """
    Reuse the existing incident-aware retrieval function.
    """

    from rag.query_vector_store import (
        retrieve_for_incident as retriever,
    )

    return retriever(
        incident=incident,
        log_evidence=log_evidence,
        model=model,
        collection=collection,
    )


def generate_reports_for_run_from_environment(
    run_id: str,
    log_path: str | Path = DEFAULT_LOG_PATH,
    max_lines_per_block: int = 5,
    report_statuses: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Run RAG-powered incident report generation using
    environment-based LLM configuration.

    LLM provider client is always closed after execution.

    Retrieval resources are initialized lazily by the
    run-level service and reused across incidents.
    """

    settings = load_llm_settings()

    client = create_llm_client(settings)

    try:

        return generate_reports_for_run(
            run_id=run_id,
            llm_client=client,
            log_path=log_path,
            max_lines_per_block=max_lines_per_block,

            retrieval_resources_loader=load_retrieval_resources,
            incident_retriever=retrieve_for_incident,

            report_statuses=report_statuses,
        )

    finally:

        close_method = getattr(client, "close", None)

        if callable(close_method):
            close_method()
