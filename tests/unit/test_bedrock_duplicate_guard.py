import socket

import botocore.session
import pytest
from botocore.awsrequest import AWSResponse

from financial_reviewer.local.bedrock_guard import (
    BedrockResponseError,
    install_duplicate_key_guard,
)

MODEL_ID = "us.anthropic.claude-3-haiku-20240307-v1:0"
VALID_TOOL_INPUT = '{"decision":{"outcome":"escalate","reason_code":"income_inconsistent"}}'
DUPLICATE_OUTCOME_INPUT = '{"decision":{"outcome":"grounded","outcome":"refuse"}}'


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("unit tests must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", refuse)


class _RawBody:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def stream(self, **_kwargs):
        yield self._body


def _converse_body(tool_input: str) -> bytes:
    return (
        '{"output":{"message":{"role":"assistant","content":[{"toolUse":'
        '{"toolUseId":"tool-1","name":"decide","input":' + tool_input + "}}]}},"
        '"stopReason":"tool_use","usage":{"inputTokens":10,"outputTokens":5,"totalTokens":15}}'
    ).encode("utf-8")


def _client(body: bytes, *, guarded: bool = True):
    client = botocore.session.get_session().create_client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="offline-test-access-key",
        aws_secret_access_key="offline-test-secret-key",
    )

    def fake_response(request, **_kwargs):
        return AWSResponse(
            request.url,
            200,
            {"content-type": "application/json", "content-length": str(len(body))},
            _RawBody(body),
        )

    client.meta.events.register("before-send.bedrock-runtime.Converse", fake_response)
    if guarded:
        install_duplicate_key_guard(client)
    return client


def _converse(client):
    return client.converse(
        modelId=MODEL_ID,
        messages=[{"role": "user", "content": [{"text": "offline"}]}],
    )


def _tool_input(response) -> dict:
    return response["output"]["message"]["content"][0]["toolUse"]["input"]


def test_valid_converse_response_is_returned():
    response = _converse(_client(_converse_body(VALID_TOOL_INPUT)))

    assert _tool_input(response) == {
        "decision": {"outcome": "escalate", "reason_code": "income_inconsistent"}
    }


def test_sdk_keeps_last_duplicate_key_without_guard():
    response = _converse(_client(_converse_body(DUPLICATE_OUTCOME_INPUT), guarded=False))

    assert _tool_input(response) == {"decision": {"outcome": "refuse"}}


def test_duplicate_key_in_tool_input_is_rejected():
    with pytest.raises(BedrockResponseError, match="repeated a JSON key"):
        _converse(_client(_converse_body(DUPLICATE_OUTCOME_INPUT)))


def test_duplicate_top_level_envelope_key_is_rejected():
    body = _converse_body(VALID_TOOL_INPUT).replace(
        b'"stopReason":"tool_use"',
        b'"stopReason":"end_turn","stopReason":"tool_use"',
    )

    with pytest.raises(BedrockResponseError, match="repeated a JSON key"):
        _converse(_client(body))


@pytest.mark.parametrize("body", [b"", b"not json", b'{"output":'])
def test_non_json_body_is_rejected(body):
    with pytest.raises(BedrockResponseError, match="not valid JSON"):
        _converse(_client(body))
