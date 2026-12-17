"""Provider selection: validated settings choose exactly one approved transport."""

from __future__ import annotations

from pathlib import Path

import pytest

from financial_reviewer.foundation.config import (
    BedrockSettings,
    LocalModelSettings,
    UnsafeRuntimeConfigurationError,
)
from financial_reviewer.local.bedrock import BedrockProvider
from financial_reviewer.local.model import OllamaModel
from financial_reviewer.local.providers import build_inference_provider
from financial_reviewer.orchestration.income_review import IncomeReviewOrchestrator

BEDROCK_MODEL = "us.anthropic.claude-haiku-5-5"


def _bedrock_settings() -> BedrockSettings:
    return BedrockSettings(model_id=BEDROCK_MODEL, allowed_model_ids=(BEDROCK_MODEL,))


def _agent_transports(orchestrator: IncomeReviewOrchestrator) -> tuple[type, type]:
    """Return the concrete transport type each decision adapter holds."""

    workflow = orchestrator._workflow  # noqa: SLF001
    verification = workflow._verification_agent._decision_model._model  # noqa: SLF001
    critic = workflow._critic_agent._decision_model._model  # noqa: SLF001
    return type(verification), type(critic)


def test_ollama_settings_build_the_ollama_adapter() -> None:
    assert type(build_inference_provider(LocalModelSettings())) is OllamaModel


def test_bedrock_settings_build_the_bedrock_provider() -> None:
    assert type(build_inference_provider(_bedrock_settings())) is BedrockProvider


def test_settings_subclass_cannot_select_a_transport() -> None:
    class SubclassedSettings(LocalModelSettings):
        pass

    with pytest.raises(TypeError):
        build_inference_provider(SubclassedSettings())


def test_unknown_settings_object_is_rejected() -> None:
    with pytest.raises(TypeError):
        build_inference_provider({"provider": "bedrock"})  # type: ignore[arg-type]


def test_orchestrator_without_settings_fails_closed_when_no_provider_is_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FINANCIAL_REVIEWER_MODEL_PROVIDER")
    with pytest.raises(UnsafeRuntimeConfigurationError):
        IncomeReviewOrchestrator.local(tmp_path / "runtime")


def test_environment_selects_ollama_by_default(tmp_path: Path) -> None:
    orchestrator = IncomeReviewOrchestrator.local(tmp_path / "runtime")
    assert _agent_transports(orchestrator) == (OllamaModel, OllamaModel)


def test_environment_selects_bedrock_for_both_decision_agents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FINANCIAL_REVIEWER_MODEL_PROVIDER", "bedrock")
    monkeypatch.setenv("FINANCIAL_REVIEWER_BEDROCK_MODEL_ID", BEDROCK_MODEL)
    monkeypatch.setenv("FINANCIAL_REVIEWER_BEDROCK_ALLOWED_MODEL_IDS", BEDROCK_MODEL)
    orchestrator = IncomeReviewOrchestrator.local(tmp_path / "runtime")
    assert _agent_transports(orchestrator) == (BedrockProvider, BedrockProvider)


def test_explicit_bedrock_settings_are_used_without_environment(tmp_path: Path) -> None:
    orchestrator = IncomeReviewOrchestrator.local(
        tmp_path / "runtime",
        settings=_bedrock_settings(),
    )
    assert _agent_transports(orchestrator) == (BedrockProvider, BedrockProvider)


def test_explicit_ollama_settings_win_over_bedrock_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FINANCIAL_REVIEWER_MODEL_PROVIDER", "bedrock")
    monkeypatch.setenv("FINANCIAL_REVIEWER_BEDROCK_MODEL_ID", BEDROCK_MODEL)
    monkeypatch.setenv("FINANCIAL_REVIEWER_BEDROCK_ALLOWED_MODEL_IDS", BEDROCK_MODEL)
    orchestrator = IncomeReviewOrchestrator.local(
        tmp_path / "runtime",
        settings=LocalModelSettings(),
    )
    assert _agent_transports(orchestrator) == (OllamaModel, OllamaModel)
