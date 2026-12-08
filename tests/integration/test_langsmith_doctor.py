from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

from langsmith.utils import (
    LangSmithAuthError,
    LangSmithConnectionError,
    LangSmithError,
    LangSmithRateLimitError,
    LangSmithRequestTimeout,
    LangSmithUserError,
)
import pytest

from financial_reviewer.evals import doctor as doctor_module
from financial_reviewer.evals import langsmith_runtime as runtime_module
from financial_reviewer.evals.langsmith_runtime import (
    LangSmithDoctorResult,
    run_langsmith_doctor,
)
from financial_reviewer.foundation.schemas import WorkflowStatus
from financial_reviewer.workflow import DocumentExtractionReviewer


TEST_API_KEY = "lsv2_pt_doctor-test-only-not-a-secret"
FAILURE_SENTINEL = "SYNTHETIC-SDK-DETAIL-MUST-NOT-BE-PRINTED"


def _environment() -> dict[str, str]:
    return {"LANGSMITH_API_KEY": TEST_API_KEY}


@pytest.fixture
def allow_test_double_doctor_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep doctor behavior tests focused while unit tests cover real attestation."""

    monkeypatch.setattr(
        runtime_module,
        "_doctor_client_matches_settings",
        lambda client, settings: True,
    )


def test_successful_doctor_performs_one_read_and_no_write(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    allow_test_double_doctor_client: None,
) -> None:
    calls: list[tuple[str, object]] = []

    class ReadOnlyClient:
        def __init__(self, **kwargs: object) -> None:
            calls.append(("construct", kwargs))
            self._headers = {}
            print(FAILURE_SENTINEL)
            print(FAILURE_SENTINEL, file=sys.stderr)

        def list_projects(self, *, limit: int):
            calls.append(("list_projects", limit))
            return iter(())

        def close(self, *, timeout: int) -> None:
            calls.append(("close", timeout))

        def create_run(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("doctor must not create a run")

    monkeypatch.setattr(runtime_module, "Client", ReadOnlyClient)

    result = run_langsmith_doctor(_environment())

    assert result.status == "ready"
    assert result.exit_code == 0
    assert [name for name, _ in calls] == ["construct", "list_projects", "close"]
    assert calls[1] == ("list_projects", 1)
    assert calls[2] == ("close", 0)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert FAILURE_SENTINEL not in result.model_dump_json()


def test_doctor_loads_only_credentials_from_private_repository_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allow_test_double_doctor_client: None,
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "\n".join(
            (
                f"LANGSMITH_API_KEY={TEST_API_KEY}",
                "UNRELATED_SECRET=must-not-be-loaded",
            )
        ),
        encoding="utf-8",
    )
    dotenv.chmod(0o600)
    captured: dict[str, object] = {}

    class ReadOnlyClient:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)
            self._headers = {}

        def list_projects(self, *, limit: int):
            return iter(())

        def close(self, *, timeout: int) -> None:
            pass

    monkeypatch.setattr(runtime_module, "DEFAULT_LANGSMITH_DOTENV_PATH", dotenv)
    monkeypatch.setattr(runtime_module, "Client", ReadOnlyClient)

    result = run_langsmith_doctor()

    assert result.status == "ready"
    assert captured["api_key"] == TEST_API_KEY
    assert "UNRELATED_SECRET" not in captured
    assert "UNRELATED_SECRET" not in runtime_module.os.environ


def test_doctor_rejects_a_group_readable_dotenv_before_client_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(f"LANGSMITH_API_KEY={TEST_API_KEY}\n", encoding="utf-8")
    dotenv.chmod(0o640)
    client_calls = 0

    def forbidden_client(**kwargs: object) -> object:
        nonlocal client_calls
        client_calls += 1
        return object()

    monkeypatch.setattr(runtime_module, "DEFAULT_LANGSMITH_DOTENV_PATH", dotenv)
    monkeypatch.setattr(runtime_module, "Client", forbidden_client)

    result = run_langsmith_doctor()

    assert result.status == "configuration_invalid"
    assert result.exit_code == 2
    assert client_calls == 0


@pytest.mark.parametrize("unsafe_kind", ["symlink", "oversize", "duplicate"])
def test_doctor_rejects_unsafe_dotenv_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unsafe_kind: str,
) -> None:
    dotenv = tmp_path / ".env"
    if unsafe_kind == "symlink":
        target = tmp_path / "credentials"
        target.write_text(f"LANGSMITH_API_KEY={TEST_API_KEY}\n", encoding="utf-8")
        target.chmod(0o600)
        dotenv.symlink_to(target)
    elif unsafe_kind == "oversize":
        dotenv.write_text(
            f"LANGSMITH_API_KEY={TEST_API_KEY}\n#" + ("x" * 16_384),
            encoding="utf-8",
        )
        dotenv.chmod(0o600)
    else:
        dotenv.write_text(
            "\n".join(
                (
                    f"LANGSMITH_API_KEY={TEST_API_KEY}",
                    f"LANGSMITH_API_KEY={TEST_API_KEY}",
                )
            ),
            encoding="utf-8",
        )
        dotenv.chmod(0o600)

    client_calls = 0

    def forbidden_client(**kwargs: object) -> object:
        nonlocal client_calls
        client_calls += 1
        return object()

    monkeypatch.setattr(runtime_module, "DEFAULT_LANGSMITH_DOTENV_PATH", dotenv)
    monkeypatch.setattr(runtime_module, "Client", forbidden_client)

    result = run_langsmith_doctor()

    assert result.status == "configuration_invalid"
    assert result.exit_code == 2
    assert client_calls == 0


def test_missing_configuration_stops_before_client_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_client(**kwargs: object) -> object:
        raise AssertionError("client construction must not occur")

    monkeypatch.setattr(runtime_module, "Client", forbidden_client)

    result = run_langsmith_doctor({})

    assert result.status == "configuration_missing"
    assert result.exit_code == 2


@pytest.mark.parametrize(
    ("failure", "expected_status", "expected_exit_code"),
    [
        (LangSmithAuthError(FAILURE_SENTINEL), "authentication_failed", 3),
        (LangSmithConnectionError(FAILURE_SENTINEL), "connection_failed", 4),
        (LangSmithRequestTimeout(FAILURE_SENTINEL), "connection_timeout", 4),
        (LangSmithRateLimitError(FAILURE_SENTINEL), "rate_limited", 4),
        (LangSmithUserError(FAILURE_SENTINEL), "configuration_invalid", 2),
        (LangSmithError(FAILURE_SENTINEL), "service_unavailable", 4),
    ],
)
def test_doctor_maps_sdk_failures_without_exposing_exception_text(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    allow_test_double_doctor_client: None,
    failure: Exception,
    expected_status: str,
    expected_exit_code: int,
) -> None:
    class FailingClient:
        def __init__(self, **kwargs: object) -> None:
            self._headers = {}

        def list_projects(self, *, limit: int):
            raise failure

    monkeypatch.setattr(runtime_module, "Client", FailingClient)

    result = run_langsmith_doctor(_environment())

    assert result.status == expected_status
    assert result.exit_code == expected_exit_code
    assert FAILURE_SENTINEL not in result.model_dump_json()
    captured = capsys.readouterr()
    assert FAILURE_SENTINEL not in captured.out
    assert FAILURE_SENTINEL not in captured.err


def test_doctor_command_prints_only_the_closed_result(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = LangSmithDoctorResult(status="ready", exit_code=0)
    monkeypatch.setattr(doctor_module, "run_langsmith_doctor", lambda: result)

    assert doctor_module.main() == 0

    rendered = capsys.readouterr()
    assert rendered.err == ""
    assert json.loads(rendered.out) == result.model_dump(mode="json")


def test_api_key_does_not_change_the_default_local_reviewer(
    tmp_path: Path,
    synthetic_submission,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network_calls = 0

    def forbidden_connect(*args: object, **kwargs: object) -> None:
        nonlocal network_calls
        network_calls += 1
        raise AssertionError("production review must remain local")

    monkeypatch.setenv("LANGSMITH_API_KEY", TEST_API_KEY)
    monkeypatch.setattr(socket.socket, "connect", forbidden_connect)
    reviewer = DocumentExtractionReviewer.local(tmp_path / "runtime")

    outcome = reviewer.review(synthetic_submission)

    assert outcome.status is WorkflowStatus.RELEASED
    assert network_calls == 0
