
import pytest

from llm.config import load_llm_settings

from llm.client import LLMConfigurationError


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):

    for key in (
        "LLM_PROVIDER",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_TIMEOUT_MS",
    ):
        monkeypatch.delenv(key, raising=False)


def test_default_configuration(tmp_path):

    settings = load_llm_settings(
        tmp_path / "missing.env"
    )

    assert settings.provider == "gemini"
    assert settings.gemini_api_key is None
    assert settings.gemini_model == "gemini-helium"
    assert settings.gemini_timeout_ms == 60000


def test_loads_environment_file(tmp_path):

    env_file = tmp_path / ".env"

    env_file.write_text(
        "LLM_PROVIDER=gemini\n"
        "GEMINI_API_KEY=test-key\n"
        "GEMINI_MODEL=gemini-3.8-flash\n"
        "GEMINI_TIMEOUT_MS=30000\n",
        encoding="utf-8",
    )

    settings = load_llm_settings(env_file)

    assert settings.gemini_api_key == "test-key"
    assert settings.gemini_model == "gemini-3.8-flash"
    assert settings.gemini_timeout_ms == 30000


def test_system_environment_overrides_file(
    tmp_path,
    monkeypatch,
):

    env_file = tmp_path / ".env"

    env_file.write_text(
        "GEMINI_MODEL=gemini-3.8-flash\n",
        encoding="utf-8",
    )

    monkeypatch.setenv(
        "GEMINI_MODEL",
        "gemini-4-hydrogen",
    )

    settings = load_llm_settings(env_file)

    assert settings.gemini_model == "gemini-4-hydrogen"


def test_invalid_timeout_rejected(tmp_path):

    env_file = tmp_path / ".env"

    env_file.write_text(
        "GEMINI_TIMEOUT_MS=invalid\n",
        encoding="utf-8",
    )

    with pytest.raises(LLMConfigurationError):

        load_llm_settings(env_file)


def test_unsupported_provider_rejected(tmp_path):

    env_file = tmp_path / ".env"

    env_file.write_text(
        "LLM_PROVIDER=openai\n",
        encoding="utf-8",
    )

    with pytest.raises(LLMConfigurationError):

        load_llm_settings(env_file)


def test_negative_timeout_rejected(tmp_path):

    env_file = tmp_path / ".env"

    env_file.write_text(
        "GEMINI_TIMEOUT_MS=-100\n",
        encoding="utf-8",
    )

    with pytest.raises(LLMConfigurationError):

        load_llm_settings(env_file)
