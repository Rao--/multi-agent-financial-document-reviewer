"""Focused tests for private, behavior-neutral Ollama usage capture."""

from __future__ import annotations

from dataclasses import fields

import httpx
import pytest

from financial_reviewer.local.model import (
    OllamaModel,
    _capture_local_model_usage,
    _LocalModelUsage,
)


class _CapturingUsageRecorder:
    """Keep only the bounded counter object supplied by the adapter."""

    def __init__(self) -> None:
        self.records: list[_LocalModelUsage] = []

    def record_local_model_usage(self, usage: _LocalModelUsage) -> None:
        self.records.append(usage)


def _install_envelope(
    monkeypatch: pytest.MonkeyPatch,
    envelope: dict[str, object],
) -> None:
    """Replace only the loopback HTTP boundary with a terminal Ollama envelope."""

    real_client = httpx.Client
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(200, json=envelope)
    )

    def client_context(_model: OllamaModel, _settings: object) -> httpx.Client:
        return real_client(
            transport=transport,
            trust_env=False,
            follow_redirects=False,
        )

    monkeypatch.setattr(OllamaModel, "_client_context", client_context)


def _generate(model: OllamaModel) -> str:
    return model.generate_structured(
        "agent3_income_critic_initial",
        "safe amount-free prompt",
        {"type": "object", "additionalProperties": False},
    )


def test_usage_capture_returns_original_output_and_keeps_only_safe_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid pair is captured without retaining envelope or content fields."""

    output = '{"decision":{"outcome":"grounded"}}'
    sentinel = "PRIVATE-CONTEXT-SENTINEL"
    _install_envelope(
        monkeypatch,
        {
            "model": "qwen2.5:3b",
            "done": True,
            "response": output,
            "prompt_eval_count": 121,
            "eval_count": 17,
            "context": [sentinel],
            "total_duration": 999_000_000,
        },
    )
    recorder = _CapturingUsageRecorder()

    with _capture_local_model_usage(recorder):
        actual = _generate(OllamaModel())

    assert actual == output
    assert recorder.records == [
        _LocalModelUsage(prompt_eval_count=121, eval_count=17)
    ]
    assert {item.name for item in fields(_LocalModelUsage)} == {
        "prompt_eval_count",
        "eval_count",
        "model_id",
        "stop_reason",
    }
    assert sentinel not in repr(recorder.records)
    assert output not in repr(recorder.records)


@pytest.mark.parametrize(
    "usage_fields",
    [
        {},
        {"prompt_eval_count": 5},
        {"eval_count": 3},
        {"prompt_eval_count": "5", "eval_count": 3},
        {"prompt_eval_count": 5, "eval_count": "3"},
        {"prompt_eval_count": True, "eval_count": 3},
        {"prompt_eval_count": 5, "eval_count": False},
        {"prompt_eval_count": 5.0, "eval_count": 3},
        {"prompt_eval_count": -1, "eval_count": 3},
        {"prompt_eval_count": 5, "eval_count": -1},
        {"prompt_eval_count": 1_000_001, "eval_count": 3},
        {"prompt_eval_count": 5, "eval_count": 1_000_001},
    ],
)
def test_missing_or_malformed_usage_is_ignored_without_changing_model_result(
    monkeypatch: pytest.MonkeyPatch,
    usage_fields: dict[str, object],
) -> None:
    """Optional metrics can never invalidate an otherwise valid model response."""

    output = '{"decision":{"outcome":"grounded"}}'
    _install_envelope(
        monkeypatch,
        {
            "model": "qwen2.5:3b",
            "done": True,
            "response": output,
            **usage_fields,
        },
    )
    recorder = _CapturingUsageRecorder()

    with _capture_local_model_usage(recorder):
        actual = _generate(OllamaModel())

    assert actual == output
    assert recorder.records == []


def test_usage_recorder_failure_cannot_change_valid_model_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observability remains subordinate to the local financial decision path."""

    class FailingRecorder:
        def record_local_model_usage(self, usage: _LocalModelUsage) -> None:
            raise RuntimeError("synthetic recorder failure")

    output = '{"decision":{"outcome":"grounded"}}'
    _install_envelope(
        monkeypatch,
        {
            "model": "qwen2.5:3b",
            "done": True,
            "response": output,
            "prompt_eval_count": 8,
            "eval_count": 2,
        },
    )

    with _capture_local_model_usage(FailingRecorder()):
        actual = _generate(OllamaModel())

    assert actual == output


def test_usage_context_is_reset_after_the_scoped_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recorder cannot receive counts from later unrelated model requests."""

    _install_envelope(
        monkeypatch,
        {
            "model": "qwen2.5:3b",
            "done": True,
            "response": "{}",
            "prompt_eval_count": 8,
            "eval_count": 2,
        },
    )
    recorder = _CapturingUsageRecorder()
    model = OllamaModel()

    with _capture_local_model_usage(recorder):
        assert _generate(model) == "{}"
    assert _generate(model) == "{}"

    assert recorder.records == [_LocalModelUsage(prompt_eval_count=8, eval_count=2)]
