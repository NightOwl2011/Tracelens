from pathlib import Path
from typing import Any

from llm.config import load_llm_settings
from llm.factory import create_llm_client
from llm.service import (
    DEFAULT_LOG_PATH,
    generate_reports_for_run,
)


def generate_reports_for_run_from_environment(
    run_id: str,
    log_path: str | Path = DEFAULT_LOG_PATH,
    max_lines_per_block: int = 5,
) -> list[dict[str, Any]]:
    """
    Run incident report generation using environment
    configuration and the selected LLM provider.

    The provider client is always closed after execution.
    """

    settings = load_llm_settings()

    client = create_llm_client(settings)

    try:

        return generate_reports_for_run(
            run_id=run_id,
            llm_client=client,
            log_path=log_path,
            max_lines_per_block=max_lines_per_block,
        )

    finally:

        close_method = getattr(client, "close", None)

        if callable(close_method):
            close_method()