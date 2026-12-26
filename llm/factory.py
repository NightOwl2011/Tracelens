from llm.client import (
    LLMConfigurationError,
    StructuredLLMClient,
)

from llm.config import (
    LLMSettings,
    load_llm_settings,
)

from llm.gemini_client import GeminiLLMClient


def create_llm_client(
    settings: LLMSettings | None = None,
) -> StructuredLLMClient:
    """
    Create the configured LLM provider client.

    The application depends on the common interface,
    not on a specific provider implementation.
    """

    if settings is None:
        settings = load_llm_settings()

    if settings.provider != "gemini":
        raise LLMConfigurationError(
            f"Unsupported LLM provider: {settings.provider}"
        )

    if (
        not settings.gemini_api_key
        or not settings.gemini_api_key.strip()
    ):
        raise LLMConfigurationError(
            "GEMINI_API_KEY is required for real LLM generation."
        )

    return GeminiLLMClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        timeout_ms=settings.gemini_timeout_ms,
    )