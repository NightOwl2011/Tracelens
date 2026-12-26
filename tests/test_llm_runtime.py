import pytest

import llm.runtime as runtime


class FakeClient:

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_runtime_uses_factory_and_closes_client(monkeypatch):

    fake_client = FakeClient()
    captured = {}

    monkeypatch.setattr(
        runtime,
        "load_llm_settings",
        lambda: "fake-settings",
    )

    monkeypatch.setattr(
        runtime,
        "create_llm_client",
        lambda settings: fake_client,
    )

    def fake_generate(**kwargs):

        captured.update(kwargs)

        return [
            {
                "incident_id": "incident-001",
                "status": "generated",
            }
        ]

    monkeypatch.setattr(
        runtime,
        "generate_reports_for_run",
        fake_generate,
    )

    result = runtime.generate_reports_for_run_from_environment(
        run_id="run-001",
        log_path="test.log",
    )

    assert result[0]["status"] == "generated"
    assert captured["run_id"] == "run-001"
    assert captured["llm_client"] is fake_client
    assert fake_client.closed is True


def test_runtime_closes_client_after_failure(monkeypatch):

    fake_client = FakeClient()

    monkeypatch.setattr(
        runtime,
        "load_llm_settings",
        lambda: "fake-settings",
    )

    monkeypatch.setattr(
        runtime,
        "create_llm_client",
        lambda settings: fake_client,
    )

    def failing_generation(**kwargs):
        raise RuntimeError("Simulated failure")

    monkeypatch.setattr(
        runtime,
        "generate_reports_for_run",
        failing_generation,
    )

    with pytest.raises(RuntimeError):

        runtime.generate_reports_for_run_from_environment(
            run_id="run-001"
        )

    assert fake_client.closed is True