"""Closed set of inference transports the agents may accept.

Why this file exists:
    The agents' seal checks compare a transport's exact type against this set.
    Adding a provider here is a reviewed code change, not a configuration option.
"""

from __future__ import annotations

from financial_reviewer.local.bedrock import BedrockProvider
from financial_reviewer.local.model import OllamaModel

APPROVED_PROVIDER_TYPES: frozenset[type] = frozenset({OllamaModel, BedrockProvider})

__all__ = ["APPROVED_PROVIDER_TYPES"]
