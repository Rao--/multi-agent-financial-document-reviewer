from financial_reviewer.local.bedrock import BedrockProvider
from financial_reviewer.local.model import InferenceProvider, OllamaModel
from financial_reviewer.local.providers import APPROVED_PROVIDER_TYPES


def test_ollama_model_satisfies_inference_provider():
    assert issubclass(OllamaModel, InferenceProvider)


def test_inference_provider_exposes_only_generate_structured():
    public_methods = {
        name
        for name, value in vars(InferenceProvider).items()
        if callable(value) and not name.startswith("_")
    }

    assert public_methods == {"generate_structured"}


def test_approved_provider_types_are_ollama_and_bedrock():
    assert APPROVED_PROVIDER_TYPES == frozenset({OllamaModel, BedrockProvider})
