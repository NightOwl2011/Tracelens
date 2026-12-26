
import os

from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from llm.client import LLMConfigurationError


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_GEMINI_MODEL = "gemini-helium"
DEFAULT_TIMEOUT_MS = 60_000


@dataclass(frozen=True)
class LLMSettings:

    provider: str

    gemini_api_key: str | None

    gemini_model: str

    gemini_timeout_ms: int


def load_llm_settings(
    env_file: str | Path | None = None,
) -> LLMSettings:
    """
    Load and validate TraceLens LLM configuration.

    System environment variables take priority over .env.
    API credentials are optional during mock development.
    """

    dotenv_path = (
        Path(env_file)
        if env_file is not None
        else PROJECT_ROOT / ".env"
    )

    load_dotenv(
        dotenv_path=dotenv_path,
        override=False,
    )

    provider = os.getenv(
        "LLM_PROVIDER",
        "gemini",
    ).strip().lower()

    if provider != "gemini":
        raise LLMConfigurationError(
            f"Unsupported LLM provider: {provider}"
        )

    api_key = (
        os.getenv("GEMINI_API_KEY", "").strip()
        or None
    )

    model = os.getenv(
        "GEMINI_MODEL",
        DEFAULT_GEMINI_MODEL,
    ).strip()

    if not model:
        raise LLMConfigurationError(
            "GEMINI_MODEL cannot be empty."
        )

    raw_timeout = os.getenv(
        "GEMINI_TIMEOUT_MS",
        str(DEFAULT_TIMEOUT_MS),
    )

    try:

        timeout_ms = int(raw_timeout)

    except ValueError as exc:

        raise LLMConfigurationError(
            "GEMINI_TIMEOUT_MS must be an integer."
        ) from exc

    if timeout_ms <= 0:
        raise LLMConfigurationError(
            "GEMINI_TIMEOUT_MS must be positive."
        )

    return LLMSettings(
        provider=provider,
        gemini_api_key=api_key,
        gemini_model=model,
        gemini_timeout_ms=timeout_ms,
    )
