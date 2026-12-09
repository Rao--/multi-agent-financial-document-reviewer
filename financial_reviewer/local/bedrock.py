"""Amazon Bedrock Converse transport for one forced structured tool call.

Why this file exists:
    Provide the Bedrock implementation of ``InferenceProvider`` so the agent-owned
    prompts and schema validation work unchanged.

What it owns:
    US geographic inference-profile allowlisting, the fixed us-east-1 endpoint,
    forced tool use, the stop-reason check, sanitized error mapping, and usage
    capture.

What it does not own:
    Prompt text, schema meaning, retries, fallback, or release decisions.
"""

from __future__ import annotations

import json
import re
from typing import Any, get_args

import botocore.session
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from financial_reviewer.local.bedrock_guard import (
    BedrockResponseError,
    install_duplicate_key_guard,
)
from financial_reviewer.local.model import (
    LocalModelError,
    LocalModelInputError,
    LocalModelResponseError,
    LocalModelUnavailableError,
    _LocalModelUsage,
    _record_local_model_usage,
)
from financial_reviewer.local.telemetry import SafeTraceStopReason, SafeTraceTaskName

BEDROCK_REGION = "us-east-1"
DEFAULT_MAX_OUTPUT_TOKENS = 1024
MAX_PROMPT_CHARS = 200_000
MAX_SCHEMA_BYTES = 64 * 1024
MAX_OUTPUT_CHARS = 64 * 1024
_CONNECT_TIMEOUT_SECONDS = 5
_READ_TIMEOUT_SECONDS = 60
_TOOL_NAME = "structured_decision"
_US_PROFILE_PATTERN = re.compile(r"^us\.[A-Za-z0-9._:-]{1,120}$")
_TASK_NAMES: frozenset[str] = frozenset(get_args(SafeTraceTaskName))
_STOP_REASONS: frozenset[str] = frozenset(get_args(SafeTraceStopReason))


def _require_us_profile(model_id: object) -> None:
    if not isinstance(model_id, str) or not _US_PROFILE_PATTERN.fullmatch(model_id):
        raise LocalModelInputError(
            "Only US geographic Bedrock inference profiles are allowed."
        )


def _detached_schema(schema: object) -> dict[str, Any]:
    if not isinstance(schema, dict) or not schema:
        raise LocalModelInputError("A non-empty response schema is required.")
    try:
        encoded = json.dumps(
            schema,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError):
        raise LocalModelInputError("The response schema is not valid JSON.") from None
    if len(encoded) > MAX_SCHEMA_BYTES:
        raise LocalModelInputError("The response schema exceeds the configured limit.")
    return json.loads(encoded)


def _approved_tool_input(response: dict[str, Any]) -> dict[str, Any]:
    try:
        content = response["output"]["message"]["content"]
        tool_uses = [
            block["toolUse"]
            for block in content
            if isinstance(block, dict) and "toolUse" in block
        ]
    except (KeyError, TypeError):
        raise LocalModelResponseError(
            "The Bedrock response did not contain the approved tool call."
        ) from None
    if (
        len(tool_uses) != 1
        or not isinstance(tool_uses[0], dict)
        or tool_uses[0].get("name") != _TOOL_NAME
        or not isinstance(tool_uses[0].get("input"), dict)
    ):
        raise LocalModelResponseError(
            "The Bedrock response did not contain the approved tool call."
        )
    return tool_uses[0]["input"]


def _client_error(error: ClientError) -> LocalModelError:
    code = error.response.get("Error", {}).get("Code", "")
    if code == "ValidationException":
        return LocalModelInputError("Bedrock rejected the request as invalid.")
    if code == "AccessDeniedException":
        return LocalModelUnavailableError(
            "Access to the approved Bedrock model was denied."
        )
    if code == "ThrottlingException":
        return LocalModelUnavailableError("Bedrock throttled the request.")
    return LocalModelUnavailableError(
        "The Bedrock service could not complete the request."
    )


class BedrockProvider:
    """Structured Converse calls restricted to approved US inference profiles."""

    __slots__ = ("_client", "_max_output_tokens", "_model_id")

    def __init__(
        self,
        *,
        model_id: str,
        allowed_model_ids: frozenset[str],
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> None:
        if not allowed_model_ids:
            raise LocalModelInputError("At least one Bedrock model must be allowlisted.")
        for allowed in allowed_model_ids:
            _require_us_profile(allowed)
        _require_us_profile(model_id)
        if model_id not in allowed_model_ids:
            raise LocalModelInputError("The Bedrock model is not on the allowlist.")
        if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 4096:
            raise LocalModelInputError("The Bedrock output token limit is invalid.")
        self._model_id = model_id
        self._max_output_tokens = max_output_tokens
        self._client = botocore.session.get_session().create_client(
            "bedrock-runtime",
            region_name=BEDROCK_REGION,
            config=Config(
                connect_timeout=_CONNECT_TIMEOUT_SECONDS,
                read_timeout=_READ_TIMEOUT_SECONDS,
                # botocore counts retries beyond the first attempt, so 0 means one request.
                retries={"max_attempts": 0, "mode": "standard"},
            ),
        )
        install_duplicate_key_guard(self._client)

    def generate_structured(
        self,
        task_name: str,
        prompt: str,
        response_schema: dict[str, Any],
    ) -> str:
        if task_name not in _TASK_NAMES:
            raise LocalModelInputError("The Bedrock task name is not approved.")
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or len(prompt) > MAX_PROMPT_CHARS
        ):
            raise LocalModelInputError(
                "The Bedrock prompt is empty or exceeds the configured limit."
            )
        schema = _detached_schema(response_schema)
        try:
            response = self._client.converse(
                modelId=self._model_id,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                toolConfig={
                    "tools": [
                        {
                            "toolSpec": {
                                "name": _TOOL_NAME,
                                "description": "Return the structured decision.",
                                "inputSchema": {"json": schema},
                            }
                        }
                    ],
                    "toolChoice": {"tool": {"name": _TOOL_NAME}},
                },
                inferenceConfig={
                    "temperature": 0,
                    "maxTokens": self._max_output_tokens,
                },
            )
        except ClientError as error:
            raise _client_error(error) from None
        except BedrockResponseError:
            raise LocalModelResponseError(
                "The Bedrock response repeated a JSON key or was not valid JSON."
            ) from None
        except BotoCoreError:
            raise LocalModelUnavailableError(
                "The Bedrock service could not complete the request."
            ) from None

        stop_reason = response.get("stopReason")
        self._record_usage(response, stop_reason)
        if stop_reason != "tool_use":
            raise LocalModelResponseError(
                "The Bedrock response did not finish with the approved tool call."
            )
        tool_input = _approved_tool_input(response)
        try:
            output = json.dumps(
                tool_input,
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError, OverflowError):
            raise LocalModelResponseError(
                "The Bedrock response contained invalid structured output."
            ) from None
        if len(output) > MAX_OUTPUT_CHARS:
            raise LocalModelResponseError(
                "The Bedrock output exceeded the configured limit."
            )
        return output

    def _record_usage(self, response: dict[str, Any], stop_reason: object) -> None:
        usage = response.get("usage")
        if not isinstance(usage, dict):
            return
        input_tokens = usage.get("inputTokens")
        output_tokens = usage.get("outputTokens")
        if type(input_tokens) is not int or type(output_tokens) is not int:
            return
        try:
            record = _LocalModelUsage(
                prompt_eval_count=input_tokens,
                eval_count=output_tokens,
                model_id=self._model_id,
                stop_reason=(
                    stop_reason
                    if isinstance(stop_reason, str) and stop_reason in _STOP_REASONS
                    else None
                ),
            )
        except ValueError:
            return
        _record_local_model_usage(record)
