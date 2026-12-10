from pathlib import Path

import pytest

from financial_reviewer.agents.agent2_verification import ProviderToolDecisionModel
from financial_reviewer.agents.agent3_critic import ProviderCriticDecisionModel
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
    ProviderToolDecisionModel(_ollama())


@pytest.mark.parametrize("transport", [_FakeTransport(), _OllamaSubclass(LocalModelSettings())])
def test_agent2_adapter_rejects_unapproved_transport(transport):
    with pytest.raises(TypeError, match="approved inference provider"):
        ProviderToolDecisionModel(transport)


def test_agent3_adapter_accepts_ollama_model():
    ProviderCriticDecisionModel(_ollama())


@pytest.mark.parametrize("transport", [_FakeTransport(), _OllamaSubclass(LocalModelSettings())])
def test_agent3_adapter_rejects_unapproved_transport(transport):
    with pytest.raises(TypeError, match="approved inference provider"):
        ProviderCriticDecisionModel(transport)


@pytest.mark.parametrize("transport", [_FakeTransport(), _OllamaSubclass(LocalModelSettings())])
def test_workflow_takes_no_model_adapter(tmp_path: Path, transport):
    # The deterministic extractor has no model slot, so no transport can enter it.
    with pytest.raises(TypeError, match="model"):
        DocumentExtractionReviewer.local(tmp_path, model=transport)
