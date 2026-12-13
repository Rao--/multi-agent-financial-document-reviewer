"""One-off Phase 3 probe for ADR-001 decision D-8.

Question: does Converse forced tool choice work on Claude Haiku 4.5 with the
tool-level ``strict`` flag unset and set, for a minimal schema and for the
production Agent 2 decision schema?

Synthetic input only. Prints one sanitized JSON line per call: no model text,
no tool input contents. Error messages come from Bedrock and are truncated.
"""

from __future__ import annotations

import json
import time
from typing import Any

import botocore.session
from botocore.config import Config
from botocore.exceptions import ClientError
from pydantic import ValidationError

from financial_reviewer.agents.agent2_verification import _ModelDecisionEnvelope
from financial_reviewer.local.bedrock_guard import install_duplicate_key_guard

MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
REGION = "us-east-1"
TOOL_NAME = "structured_decision"
PROMPT = (
    "SYNTHETIC TEST DATA ONLY. Two synthetic pay stubs show the same gross pay. "
    "Return exactly one decision by calling the tool."
)

MINIMAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "outcome": {"type": "string", "enum": ["grounded", "escalate"]},
        "reason_code": {"type": "string", "enum": ["income_consistent", "income_inconsistent"]},
    },
    "required": ["outcome", "reason_code"],
    "additionalProperties": False,
}


def _client() -> Any:
    client = botocore.session.get_session().create_client(
        "bedrock-runtime",
        region_name=REGION,
        config=Config(
            connect_timeout=5,
            read_timeout=300,
            retries={"max_attempts": 0, "mode": "standard"},
        ),
    )
    install_duplicate_key_guard(client)
    return client


def _tool_config(schema: dict[str, Any], strict: bool | None) -> dict[str, Any]:
    spec: dict[str, Any] = {"name": TOOL_NAME, "inputSchema": {"json": schema}}
    if strict is not None:
        spec["strict"] = strict
    return {"tools": [{"toolSpec": spec}], "toolChoice": {"tool": {"name": TOOL_NAME}}}


def _tool_input(response: dict[str, Any]) -> dict[str, Any] | None:
    for block in response.get("output", {}).get("message", {}).get("content", []):
        if "toolUse" in block:
            tool_input = block["toolUse"].get("input")
            if isinstance(tool_input, dict):
                return tool_input
    return None


def _validate(case: str, tool_input: dict[str, Any] | None) -> bool:
    if tool_input is None:
        return False
    if case == "minimal":
        return (
            set(tool_input) == {"outcome", "reason_code"}
            and tool_input["outcome"] in {"grounded", "escalate"}
            and tool_input["reason_code"] in {"income_consistent", "income_inconsistent"}
        )
    try:
        _ModelDecisionEnvelope.model_validate(tool_input)
    except ValidationError:
        return False
    return True


def _run(client: Any, case: str, schema: dict[str, Any], strict: bool | None) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        response = client.converse(
            modelId=MODEL_ID,
            messages=[{"role": "user", "content": [{"text": PROMPT}]}],
            inferenceConfig={"maxTokens": 512, "temperature": 0},
            toolConfig=_tool_config(schema, strict),
        )
    except ClientError as error:
        detail = error.response.get("Error", {})
        return {
            "ok": False,
            "error_code": detail.get("Code", "ClientError"),
            "error_message": str(detail.get("Message", ""))[:300],
            "seconds": round(time.perf_counter() - started, 2),
        }
    except Exception as error:  # botocore parameter or guard errors
        return {
            "ok": False,
            "error_code": type(error).__name__,
            "error_message": str(error)[:300],
            "seconds": round(time.perf_counter() - started, 2),
        }
    usage = response.get("usage", {})
    tool_input = _tool_input(response)
    return {
        "ok": True,
        "stop_reason": response.get("stopReason"),
        "input_tokens": usage.get("inputTokens"),
        "output_tokens": usage.get("outputTokens"),
        "tool_input_present": tool_input is not None,
        "validated": _validate(case, tool_input),
        "seconds": round(time.perf_counter() - started, 2),
    }


def main() -> None:
    client = _client()
    cases = [
        ("minimal", MINIMAL_SCHEMA),
        ("production_decision_envelope", _ModelDecisionEnvelope.model_json_schema()),
    ]
    for case, schema in cases:
        for strict in (None, True):
            result = _run(client, "minimal" if case == "minimal" else case, schema, strict)
            print(json.dumps({"case": case, "strict": strict, **result}, sort_keys=True))


if __name__ == "__main__":
    main()
