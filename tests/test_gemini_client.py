
import json

import pytest

from llm.gemini_client import GeminiLLMClient

from llm.client import (
    LLMConfigurationError,
    LLMProviderError,
    LLMResponseError,
    LLMTimeoutError,
)

from llm.schemas import IncidentReport


VALID_REPORT = {
    "summary": "An anomalous HDFS block was detected.",
    "evidence_assessment": "sufficient",
    "evidence": [
        {"evidence_id": "detector.baseline"}
    ],
    "possible_causes": [],
    "suggested_checks": [],
    "uncertainty": "The underlying cause is not confirmed.",
}


class FakeResponse:

    def __init__(self, output_text):
        self.output_text = output_text


class FakeInteractions:

    def __init__(self, output_text=None, error=None):
        self.output_text = output_text
        self.error = error
        self.last_request = None

    def create(self, **kwargs):

        self.last_request = kwargs

        if self.error:
            raise self.error

        return FakeResponse(self.output_text)


class FakeSDKClient:

    def __init__(self, interactions):
        self.interactions = interactions


def create_test_client(output_text=None, error=None):

    interactions = FakeInteractions(
        output_text=output_text,
        error=error,
    )

    sdk = FakeSDKClient(interactions)

    client = GeminiLLMClient(
        api_key="test-key",
        sdk_client=sdk,
    )

    return client, interactions


def test_successful_structured_response():

    client, interactions = create_test_client(
        json.dumps(VALID_REPORT)
    )

    result = client.generate_structured_output(
        system_instruction="Analyze evidence carefully.",
        prompt="Investigate the supplied HDFS evidence.",
        output_schema=IncidentReport,
    )

    assert{
        interactions.last_request["response_format"]
        == IncidentReport.model_json_schema()
    }
    assert interactions.last_request["generation_config"] == {
        "thinking_level": "low"
    }
def test_provider_timeout():

    client, _ = create_test_client(
        error=TimeoutError("Request timed out")
    )

    with pytest.raises(LLMTimeoutError):

        client.generate_structured_output(
            system_instruction="Analyze.",
            prompt="Investigate.",
            output_schema=IncidentReport,
        )


def test_provider_failure():

    client, _ = create_test_client(
        error=RuntimeError("Provider unavailable")
    )

    with pytest.raises(LLMProviderError):

        client.generate_structured_output(
            system_instruction="Analyze.",
            prompt="Investigate.",
            output_schema=IncidentReport,
        )


def test_invalid_response():

    client, _ = create_test_client(
        output_text='{"summary": "Incomplete response"}'
    )

    with pytest.raises(LLMResponseError):

        client.generate_structured_output(
            system_instruction="Analyze.",
            prompt="Investigate.",
            output_schema=IncidentReport,
        )


def test_missing_api_key():

    with pytest.raises(LLMConfigurationError):

        GeminiLLMClient(
            api_key=None,
        )

