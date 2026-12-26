import pytest

import llm.factory as factory

from llm.config import LLMSettings

from llm.client import LLMConfigurationError


def valid_settings():

    return LLMSettings(
        provider="gemini",
        gemini_api_key="test-api-key",
        gemini_model="gemini-4-hydrogen",
        gemini_timeout_ms=60000,
    )


def test_creates_gemini_client(monkeypatch):

    captured = {}

    def fake_gemini_client(**kwargs):

        captured.update(kwargs)

        return "fake-client"

    monkeypatch.setattr(
        factory,
        "GeminiLLMClient",
        fake_gemini_client,
    )

    client = factory.create_llm_client(
        valid_settings()
    )

    assert client == "fake-client"

    assert captured == {
        "api_key": "test-api-key",
        "model": "gemini-4-hydrogen",
        "timeout_ms": 60000,
    }


def test_missing_api_key_rejected():

    settings = valid_settings()

    settings = LLMSettings(
        provider="gemini",
        gemini_api_key=None,
        gemini_model=settings.gemini_model,
        gemini_timeout_ms=settings.gemini_timeout_ms,
    )

    with pytest.raises(LLMConfigurationError):

        factory.create_llm_client(settings)


def test_unsupported_provider_rejected():

    settings = LLMSettings(
        provider="openai",
        gemini_api_key="test-key",
        gemini_model="test-model",
        gemini_timeout_ms=60000,
    )

    with pytest.raises(LLMConfigurationError):

        factory.create_llm_client(settings)