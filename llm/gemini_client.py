
import logging

from typing import TypeVar

from pydantic import BaseModel, ValidationError

from google import genai
from google.genai import types

from llm.client import (
    LLMConfigurationError,
    LLMProviderError,
    LLMResponseError,
    LLMTimeoutError,
)


logger = logging.getLogger(__name__)

ResponseT = TypeVar("ResponseT", bound=BaseModel)


class GeminiLLMClient:
    """
    Gemini implementation of StructuredLLMClient.

    Uses the Gemini Interactions API and validates
    structured responses with Pydantic.
    """

    def __init__(
        self,
        api_key: str | None,
        model: str = "gemini-helium",
        timeout_ms: int = 60_000,
        sdk_client=None,
    ):

        if not isinstance(model, str) or not model.strip():
            raise LLMConfigurationError(
                "A valid Gemini model name is required."
            )

        if timeout_ms <= 0:
            raise LLMConfigurationError(
                "Timeout must be greater than zero."
            )

        self.model = model.strip()
        self.timeout_ms = timeout_ms

        if sdk_client is not None:
            # Used for isolated tests with a mocked SDK.
            self._client = sdk_client

        else:

            if not api_key or not api_key.strip():
                raise LLMConfigurationError(
                    "GEMINI_API_KEY is not configured."
                )

            try:
                self._client = genai.Client(
                    api_key=api_key.strip(),
                    http_options=types.HttpOptions(
                        timeout=timeout_ms
                    ),
                )

            except Exception as exc:
                raise LLMConfigurationError(
                    "Unable to initialize Gemini client."
                ) from exc

    @staticmethod
    def _is_timeout_error(exc: Exception) -> bool:

        error_name = type(exc).__name__.lower()

        status_code = getattr(exc, "code", None)

        return (
            isinstance(exc, TimeoutError)
            or "timeout" in error_name
            or status_code in (408, 504, "408", "504")
            or "deadline_exceeded" in str(exc).lower()
        )

    def generate_structured_output(
        self,
        *,
        system_instruction: str,
        prompt: str,
        output_schema: type[ResponseT],
    ) -> ResponseT:

        if not system_instruction.strip() or not prompt.strip():
            raise LLMConfigurationError(
                "System instruction and prompt cannot be empty."
            )

        if not issubclass(output_schema, BaseModel):
            raise LLMConfigurationError(
                "Output schema must be a Pydantic BaseModel."
            )

        # Ask Gemini for JSON matching the Pydantic schema.
        response_format = {
            "type": "text",
            "mime_type": "application/json",
            "schema": output_schema.model_json_schema(),
        }
        
        try:

            interaction = self._client.interactions.create(
                model=self.model,
                system_instruction=system_instruction,
                input=prompt,
                response_format=response_format,
                generation_config={
                    "thinking_level": "low",
                },
                store=False,
            )

        except Exception as exc:

            if self._is_timeout_error(exc):
                raise LLMTimeoutError(
                    "Gemini request exceeded its timeout."
                ) from exc

            logger.exception(
                "Gemini provider request failed."
            )

            raise LLMProviderError(
                "Gemini provider request failed."
            ) from exc

        output_text = getattr(
            interaction,
            "output_text",
            None,
        )

        if not isinstance(output_text, str) or not output_text.strip():
            raise LLMResponseError(
                "Gemini returned an empty response."
            )

        try:

            return output_schema.model_validate_json(
                output_text
            )

        except (ValidationError, ValueError, TypeError) as exc:

            raise LLMResponseError(
                "Gemini response did not match the expected schema."
            ) from exc

    def close(self) -> None:
        """Release underlying HTTP resources."""

        close_method = getattr(self._client, "close", None)

        if callable(close_method):
            close_method()
