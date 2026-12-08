from pathlib import Path

import pytest

from financial_reviewer.agents.agent2_verification import OllamaIncomeToolDecisionModel
from financial_reviewer.agents.agent3_critic import OllamaCriticDecisionModel
from financial_reviewer.foundation.config import LocalModelSettings
from financial_reviewer.local.model import OllamaModel, OllamaProvider
from financial_reviewer.workflow import DocumentExtractionReviewer


class _FakeTransport:
    def generate_structured(self, task_name, prompt, response_schema):
        return "{}"


class _OllamaSubclass(OllamaModel):
    pass


def _ollama() -> OllamaModel:
    return OllamaModel(LocalModelSettings())


def test_ollama_provider_is_the_ollama_model_class():
    assert OllamaProvider is OllamaModel


def test_agent2_adapter_accepts_ollama_model():
    OllamaIncomeToolDecisionModel(_ollama())


@pytest.mark.parametrize("transport", [_FakeTransport(), _OllamaSubclass(LocalModelSettings())])
def test_agent2_adapter_rejects_unapproved_transport(transport):
    with pytest.raises(TypeError, match="approved local Ollama model adapter"):
        OllamaIncomeToolDecisionModel(transport)


def test_agent3_adapter_accepts_ollama_model():
    OllamaCriticDecisionModel(_ollama())


@pytest.mark.parametrize("transport", [_FakeTransport(), _OllamaSubclass(LocalModelSettings())])
def test_agent3_adapter_rejects_unapproved_transport(transport):
    with pytest.raises(TypeError, match="approved local Ollama adapter"):
        OllamaCriticDecisionModel(transport)


@pytest.mark.parametrize("transport", [_FakeTransport(), _OllamaSubclass(LocalModelSettings())])
def test_workflow_rejects_unapproved_model(tmp_path: Path, transport):
    with pytest.raises(TypeError, match="loopback-only Ollama adapter"):
        DocumentExtractionReviewer.local(tmp_path, settings=LocalModelSettings(), model=transport)
