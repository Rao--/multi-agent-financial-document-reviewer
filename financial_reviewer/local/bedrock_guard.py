"""Reject duplicate JSON keys in Bedrock Converse responses before the SDK parses them.

botocore parses response bodies with plain ``json.loads``, which keeps the last
value of a repeated key without error. This guard runs on the raw body during
botocore's ``before-parse`` event and applies the same duplicate-key rule as
the local Ollama adapter.
"""

from __future__ import annotations

import json
from typing import Any

from botocore.client import BaseClient

BEDROCK_RUNTIME_SERVICE_ID = "bedrock-runtime"
CONVERSE_OPERATION = "Converse"


class BedrockResponseError(RuntimeError):
    """Sanitized rejection of a Bedrock response body."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for key, value in pairs:
        if key in parsed:
            raise BedrockResponseError("The Bedrock response repeated a JSON key.")
        parsed[key] = value
    return parsed


def _guard_raw_body(response_dict: dict[str, Any], **_: Any) -> None:
    body = response_dict.get("body")
    if not isinstance(body, bytes):
        raise BedrockResponseError("The Bedrock response body is not bytes.")
    try:
        json.loads(body, object_pairs_hook=_reject_duplicate_keys)
    except ValueError:
        raise BedrockResponseError("The Bedrock response was not valid JSON.") from None


def install_duplicate_key_guard(client: BaseClient) -> None:
    client.meta.events.register(
        f"before-parse.{BEDROCK_RUNTIME_SERVICE_ID}.{CONVERSE_OPERATION}",
        _guard_raw_body,
    )
