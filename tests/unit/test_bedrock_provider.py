import json
import socket
from dataclasses import dataclass, field

import pytest
from botocore.awsrequest import AWSResponse
from botocore.exceptions import ReadTimeoutError
from pydantic import ValidationError

import financial_reviewer.local.bedrock as bedrock_module
from financial_reviewer.local.bedrock import BedrockProvider
from financial_reviewer.local.model import (
    InferenceProvider,
    LocalModelInputError,
    LocalModelResponseError,
    LocalModelUnavailableError,
    _capture_local_model_usage,
)
from financial_reviewer.local.providers import APPROVED_PROVIDER_TYPES
from financial_reviewer.local.telemetry import SanitizedTraceDetails

MODEL_ID = "us.anthropic.claude-haiku-5-5"
SCHEMA = {"type": "object", "properties": {"decision": {"type": "object"}}}
PROMPT = "Decide the income comparison. SYNTHETIC CANARY 7f3a"
VALID_TOOL_INPUT = '{"decision":{"outcome":"escalate","reason_code":"income_inconsistent"}}'
DUPLICATE_TOOL_INPUT = '{"decision":{"outcome":"grounded","outcome":"refuse"}}'


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("unit tests must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "offline-test-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "offline-test-secret-key")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)


class _Raw:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def stream(self, **_kwargs):
        yield self._body


@dataclass
class _Recorder:
    records: list = field(default_factory=list)

    def record_local_model_usage(self, usage) -> None:
        self.records.append(usage)


def _converse_body(
    tool_input: str,
    *,
    stop_reason: str = "tool_use",
    tool_name: str = "structured_decision",
) -> bytes:
    return (
        '{"output":{"message":{"role":"assistant","content":[{"toolUse":'
        '{"toolUseId":"tool-1","name":"' + tool_name + '","input":' + tool_input + "}}]}},"
        '"stopReason":"' + stop_reason + '",'
        '"usage":{"inputTokens":10,"outputTokens":5,"totalTokens":15}}'
    ).encode("utf-8")


def _provider(responder, *, model_id: str = MODEL_ID) -> tuple[BedrockProvider, list]:
    provider = BedrockProvider(
        model_id=model_id,
        allowed_model_ids=frozenset({model_id}),
    )
    requests: list = []

    def send(request, **_kwargs):
        requests.append(request)
        return responder(request)

    provider._client.meta.events.register("before-send.bedrock-runtime.Converse", send)
    return provider, requests


def _ok(body: bytes):
    def respond(request):
        return AWSResponse(
            request.url,
            200,
            {"content-type": "application/json", "content-length": str(len(body))},
            _Raw(body),
        )

    return respond


def _error(status: int, code: str, message: str = "upstream said no"):
    body = json.dumps({"__type": code, "message": message}).encode("utf-8")

    def respond(request):
        return AWSResponse(
            request.url,
            status,
            {"content-type": "application/json", "content-length": str(len(body))},
            _Raw(body),
        )

    return respond


def _timeout(request):
    raise ReadTimeoutError(endpoint_url=request.url)


def _structured(provider: BedrockProvider, task_name: str = "agent3_income_critic_initial") -> str:
    return provider.generate_structured(task_name, PROMPT, SCHEMA)


def test_bedrock_provider_satisfies_inference_provider_and_approved_set():
    assert issubclass(BedrockProvider, InferenceProvider)
    assert BedrockProvider in APPROVED_PROVIDER_TYPES


def test_success_returns_the_forced_tool_input_as_json():
    provider, _ = _provider(_ok(_converse_body(VALID_TOOL_INPUT)))

    assert json.loads(_structured(provider)) == {
        "decision": {"outcome": "escalate", "reason_code": "income_inconsistent"}
    }


def test_request_is_pinned_to_profile_forced_tool_and_no_strict_flag():
    provider, requests = _provider(_ok(_converse_body(VALID_TOOL_INPUT)))

    _structured(provider)
    body = json.loads(requests[0].body)

    assert f"/model/{MODEL_ID}/converse" in requests[0].url
    assert "modelId" not in body
    assert body["toolConfig"]["toolChoice"] == {"tool": {"name": "structured_decision"}}
    assert body["inferenceConfig"]["temperature"] == 0
    assert "strict" not in body["toolConfig"]["tools"][0]["toolSpec"]
    assert provider._client.meta.region_name == "us-east-1"


@pytest.mark.parametrize("stop_reason", ["end_turn", "max_tokens", "content_filtered"])
def test_stop_reason_other_than_tool_use_is_rejected(stop_reason):
    provider, _ = _provider(_ok(_converse_body(VALID_TOOL_INPUT, stop_reason=stop_reason)))

    with pytest.raises(LocalModelResponseError, match="did not finish with the approved tool call"):
        _structured(provider)


def test_wrong_tool_name_is_rejected():
    provider, _ = _provider(_ok(_converse_body(VALID_TOOL_INPUT, tool_name="other_tool")))

    with pytest.raises(LocalModelResponseError, match="approved tool call"):
        _structured(provider)


def test_text_only_reply_without_tool_block_is_rejected():
    body = (
        '{"output":{"message":{"role":"assistant","content":[{"text":"hello"}]}},'
        '"stopReason":"tool_use","usage":{"inputTokens":1,"outputTokens":1,"totalTokens":2}}'
    ).encode("utf-8")
    provider, _ = _provider(_ok(body))

    with pytest.raises(LocalModelResponseError, match="approved tool call"):
        _structured(provider)


def test_duplicate_key_in_tool_input_is_rejected():
    provider, _ = _provider(_ok(_converse_body(DUPLICATE_TOOL_INPUT)))

    with pytest.raises(LocalModelResponseError, match="repeated a JSON key"):
        _structured(provider)


def test_output_over_the_size_limit_is_rejected(monkeypatch):
    monkeypatch.setattr(bedrock_module, "MAX_OUTPUT_CHARS", 20)
    provider, _ = _provider(_ok(_converse_body(VALID_TOOL_INPUT)))

    with pytest.raises(LocalModelResponseError, match="exceeded the configured limit"):
        _structured(provider)


def test_throttling_is_mapped_without_retry():
    provider, requests = _provider(_error(429, "ThrottlingException"))

    with pytest.raises(LocalModelUnavailableError, match="throttled"):
        _structured(provider)
    assert len(requests) == 1


def test_access_denied_is_mapped():
    provider, _ = _provider(_error(403, "AccessDeniedException"))

    with pytest.raises(LocalModelUnavailableError, match="denied"):
        _structured(provider)


def test_service_unavailable_is_mapped():
    provider, _ = _provider(_error(503, "ServiceUnavailableException"))

    with pytest.raises(LocalModelUnavailableError, match="could not complete"):
        _structured(provider)


def test_read_timeout_is_mapped_to_unavailable():
    provider, _ = _provider(_timeout)

    with pytest.raises(LocalModelUnavailableError, match="could not complete"):
        _structured(provider)


def test_validation_exception_is_an_input_error():
    provider, _ = _provider(_error(400, "ValidationException"))

    with pytest.raises(LocalModelInputError, match="rejected the request"):
        _structured(provider)


def test_error_messages_never_echo_the_prompt():
    provider, _ = _provider(_error(429, "ThrottlingException", message=PROMPT))

    with pytest.raises(LocalModelUnavailableError) as raised:
        _structured(provider)
    assert "SYNTHETIC CANARY" not in str(raised.value)


def test_global_profile_is_rejected_before_any_client_is_created():
    with pytest.raises(LocalModelInputError, match="US geographic"):
        BedrockProvider(
            model_id="global.anthropic.claude-haiku-5-5",
            allowed_model_ids=frozenset({"global.anthropic.claude-haiku-5-5"}),
        )


def test_global_profile_in_allowlist_is_rejected():
    with pytest.raises(LocalModelInputError, match="US geographic"):
        BedrockProvider(
            model_id=MODEL_ID,
            allowed_model_ids=frozenset({MODEL_ID, "global.anthropic.claude-haiku-5-5"}),
        )


def test_model_outside_the_allowlist_is_rejected():
    with pytest.raises(LocalModelInputError, match="allowlist"):
        BedrockProvider(
            model_id="us.anthropic.claude-sonnet-5-5",
            allowed_model_ids=frozenset({MODEL_ID}),
        )


def test_unapproved_task_name_is_rejected_before_the_call():
    provider, requests = _provider(_ok(_converse_body(VALID_TOOL_INPUT)))

    with pytest.raises(LocalModelInputError, match="task name"):
        provider.generate_structured("unknown_task", PROMPT, SCHEMA)
    assert requests == []


def test_usage_and_call_metadata_are_recorded_without_content():
    provider, _ = _provider(_ok(_converse_body(VALID_TOOL_INPUT)))
    recorder = _Recorder()

    with _capture_local_model_usage(recorder):
        _structured(provider)

    (usage,) = recorder.records
    assert usage.prompt_eval_count == 10
    assert usage.eval_count == 5
    assert usage.model_id == MODEL_ID
    assert usage.stop_reason == "tool_use"
    assert "CANARY" not in repr(usage)


def test_telemetry_rejects_non_profile_model_ids_and_unknown_stop_reasons():
    with pytest.raises(ValidationError):
        SanitizedTraceDetails(model_id="global.anthropic.claude-haiku-5-5")
    with pytest.raises(ValidationError):
        SanitizedTraceDetails(stop_reason="made_up_reason")
