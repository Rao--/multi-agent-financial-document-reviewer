"""Closed set of inference transports the agents may accept.

Why this file exists:
    The agents' seal checks compare a transport's exact type against this set.
    Adding a provider here is a reviewed code change, not a configuration option.
"""

from __future__ import annotations

from financial_reviewer.foundation.config import BedrockSettings, LocalModelSettings
from financial_reviewer.local.bedrock import BedrockProvider
from financial_reviewer.local.model import InferenceProvider, OllamaModel

APPROVED_PROVIDER_TYPES: frozenset[type] = frozenset({OllamaModel, BedrockProvider})


def build_inference_provider(
    settings: LocalModelSettings | BedrockSettings,
) -> InferenceProvider:
    """Construct the one approved transport that the validated settings select.

    Exact type checks mean a settings subclass cannot pick a transport on its
    own; the provider is chosen only by the two reviewed settings types.
    """

    if type(settings) is LocalModelSettings:
        return OllamaModel(settings)
    if type(settings) is BedrockSettings:
        return BedrockProvider(
            model_id=settings.model_id,
            allowed_model_ids=frozenset(settings.allowed_model_ids),
            max_output_tokens=settings.max_output_tokens,
        )
    raise TypeError("The inference settings type is not an approved provider.")


__all__ = ["APPROVED_PROVIDER_TYPES", "build_inference_provider"]
