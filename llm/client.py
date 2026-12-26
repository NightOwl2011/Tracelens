
from typing import Protocol, TypeVar

from pydantic import BaseModel


# Generic type representing any Pydantic response schema.
ResponseT = TypeVar(
    "ResponseT",
    bound=BaseModel,
)


class LLMClientError(Exception):
    """Base exception for LLM client failures."""


class LLMConfigurationError(LLMClientError):
    """Invalid or missing LLM configuration."""


class LLMTimeoutError(LLMClientError):
    """The LLM provider did not respond in time."""


class LLMProviderError(LLMClientError):
    """The external LLM provider returned an error."""


class LLMResponseError(LLMClientError):
    """The provider returned an invalid response."""


class StructuredLLMClient(Protocol):
    """
    Provider-independent interface for structured
    LLM generation.

    Any provider implementation must return a
    validated Pydantic model.
    """

    def generate_structured_output(
        self,
        *,
        system_instruction: str,
        prompt: str,
        output_schema: type[ResponseT],
    ) -> ResponseT:
        """
        Generate structured output using an LLM.

        Parameters:
            system_instruction: Rules governing model behaviour.
            prompt: Incident evidence and analysis context.
            output_schema: Expected Pydantic response model.

        Returns:
            A validated instance of output_schema.

        Raises:
            LLMConfigurationError
            LLMTimeoutError
            LLMProviderError
            LLMResponseError
        """

        ...
