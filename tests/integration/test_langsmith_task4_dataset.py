"""Task 4B synchronizes three safe specs without reviewer or trace traffic."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import pytest
from pydantic import SecretStr
from requests import PreparedRequest, Request, Response, Session
from requests.exceptions import Timeout

from financial_reviewer.evals import sync_pilot_dataset as command_module
from financial_reviewer.evals.langsmith_dataset import (
    Task4DatasetSyncError,
    Task4DatasetSyncReceipt,
    _Task4DatasetOnlySession,
    synchronize_task4_pilot_dataset,
)
from financial_reviewer.evals.langsmith_runtime import (
    LANGSMITH_EVALUATION_API_URL,
    LangSmithEvalSettings,
)
from financial_reviewer.evals.pilot_dataset import (
    TASK4_PILOT_CASE_IDS,
    Task4PilotManifest,
    load_task4_pilot_manifest,
)
from financial_reviewer.evals.sync_pilot_dataset import (
    Task4DatasetCommandResult,
    main,
    run_task4_pilot_dataset_sync,
)


DATASET_ID = UUID("72a86761-d93a-4c09-9154-c10f81000110")
PRIVATE_SENTINEL = "PRIVATE-DOCUMENT-MATERIAL-MUST-NOT-ESCAPE"


def _settings() -> LangSmithEvalSettings:
    return LangSmithEvalSettings(
        api_url=LANGSMITH_EVALUATION_API_URL,
        api_key=SecretStr("lsv2_pt_task4-test-only"),
        workspace_id=UUID("ba4f8976-9111-4111-8111-111111111111"),
        project_name="financial-reviewer-week4-evals",
    )


def _response(request: PreparedRequest, payload: object, status: int = 200) -> Response:
    response = Response()
    response.status_code = status
    response.request = request
    response.headers["Content-Type"] = "application/json"
    response._content = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return response


class _FakeLangSmithDatasetServer:
    def __init__(self) -> None:
        self.dataset: dict[str, object] | None = None
        self.examples: dict[str, dict[str, object]] = {}
        self.requests: list[tuple[str, str, object | None]] = []
        self.fail_status: int | None = None
        self.fail_route: tuple[str, str, int] | None = None
        self.raise_timeout = False
        self.fail_example_post_at: int | None = None
        self.example_post_count = 0
        self.corrupt_final_example_read = False
        self.example_read_count = 0

    def _dataset_record(self, body: dict[str, object]) -> dict[str, object]:
        extra = cast(dict[str, object], body["extra"])
        return {
            "id": str(DATASET_ID),
            "name": body["name"],
            "description": body["description"],
            "data_type": body["data_type"],
            "created_at": "2026-09-06T12:00:00+00:00",
            "modified_at": None,
            "inputs_schema_definition": body["inputs_schema_definition"],
            "outputs_schema_definition": body["outputs_schema_definition"],
            "metadata": extra["metadata"],
        }

    def _example_record(self, body: dict[str, object]) -> dict[str, object]:
        metadata = deepcopy(body["metadata"])
        assert isinstance(metadata, dict)
        metadata["dataset_split"] = ["base"]
        return {
            "id": body["id"],
            "dataset_id": body["dataset_id"],
            "inputs": deepcopy(body["inputs"]),
            "outputs": deepcopy(body["outputs"]),
            "metadata": metadata,
            "created_at": body.get(
                "created_at", datetime.now(timezone.utc).isoformat()
            ),
            "modified_at": None,
            "source_run_id": None,
            "attachment_urls": None,
        }

    def send(
        self,
        session: Session,
        request: PreparedRequest,
        **kwargs: object,
    ) -> Response:
        del session, kwargs
        if self.raise_timeout:
            raise Timeout("private-timeout-detail")
        parsed = urlsplit(request.url or "")
        body = json.loads(request.body) if request.body else None
        self.requests.append((request.method or "", parsed.path, deepcopy(body)))
        if (
            self.fail_route is not None
            and (request.method, parsed.path) == self.fail_route[:2]
        ):
            return _response(
                request,
                {"detail": PRIVATE_SENTINEL},
                self.fail_route[2],
            )
        if self.fail_status is not None:
            return _response(request, {"detail": PRIVATE_SENTINEL}, self.fail_status)

        query = parse_qs(parsed.query)
        if request.method == "GET" and parsed.path == "/datasets":
            rows = (
                [deepcopy(self.dataset)]
                if self.dataset is not None
                and query.get("name") == [self.dataset["name"]]
                else []
            )
            return _response(request, rows)
        if request.method == "POST" and parsed.path == "/datasets":
            assert isinstance(body, dict)
            self.dataset = self._dataset_record(body)
            return _response(request, deepcopy(self.dataset), 201)
        if request.method == "GET" and parsed.path == "/examples":
            self.example_read_count += 1
            rows = list(deepcopy(self.examples).values())
            rows.sort(key=lambda item: cast(str, item["id"]))
            if self.corrupt_final_example_read and self.example_read_count >= 2:
                rows = rows[:-1]
            offset = int(query["offset"][0])
            limit = int(query["limit"][0])
            return _response(request, rows[offset : offset + limit])
        if request.method == "POST" and parsed.path == "/examples":
            self.example_post_count += 1
            if self.example_post_count == self.fail_example_post_at:
                return _response(request, {"detail": PRIVATE_SENTINEL}, 503)
            assert isinstance(body, dict)
            record = self._example_record(body)
            self.examples[cast(str, record["id"])] = record
            return _response(request, deepcopy(record), 201)
        if request.method == "PATCH" and parsed.path.startswith("/examples/"):
            assert isinstance(body, dict)
            record = self._example_record(body)
            self.examples[cast(str, record["id"])] = record
            return _response(request, {"updated": True})
        return _response(request, {"detail": "unhandled"}, 404)


@pytest.fixture
def fake_server(monkeypatch: pytest.MonkeyPatch) -> _FakeLangSmithDatasetServer:
    server = _FakeLangSmithDatasetServer()
    monkeypatch.setattr(
        Session,
        "send",
        lambda session, request, **kwargs: server.send(
            session, request, **kwargs
        ),
    )
    return server


def _sync(manifest: Task4PilotManifest | None = None) -> Task4DatasetSyncReceipt:
    return synchronize_task4_pilot_dataset(
        settings=_settings(),
        manifest=manifest or load_task4_pilot_manifest(),
    )


def test_initial_sync_creates_dataset_and_exact_three_examples(
    fake_server: _FakeLangSmithDatasetServer,
) -> None:
    receipt = _sync()

    assert receipt.dataset_id == DATASET_ID
    assert receipt.dataset_created is True
    assert receipt.examples_created == 3
    assert receipt.examples_updated == 0
    assert receipt.examples_unchanged == 0
    assert receipt.verified_example_count == 3
    assert len(fake_server.examples) == 3
    assert tuple(
        fake_server.examples[str(example_id)]["inputs"]["case_id"]
        for example_id in (example.id for example in load_task4_pilot_manifest().examples)
    ) == TASK4_PILOT_CASE_IDS
    assert {path for _, path, _ in fake_server.requests}.issubset(
        {"/datasets", "/examples"}
    )


def test_second_sync_is_idempotent_and_performs_no_mutation(
    fake_server: _FakeLangSmithDatasetServer,
) -> None:
    first = _sync()
    request_count = len(fake_server.requests)

    second = _sync()
    second_requests = fake_server.requests[request_count:]

    assert first.dataset_id == second.dataset_id
    assert second.dataset_created is False
    assert second.examples_created == 0
    assert second.examples_updated == 0
    assert second.examples_unchanged == 3
    assert second.verified_example_count == 3
    assert all(method == "GET" for method, _, _ in second_requests)
    assert len(fake_server.examples) == 3
    assert all(
        example["metadata"]["dataset_split"] == ["base"]
        for example in fake_server.examples.values()
    )


def test_nonstandard_platform_split_is_rejected_before_mutation(
    fake_server: _FakeLangSmithDatasetServer,
) -> None:
    _sync()
    example = next(iter(fake_server.examples.values()))
    metadata = cast(dict[str, object], example["metadata"])
    metadata["dataset_split"] = ["foreign"]
    fake_server.requests.clear()

    with pytest.raises(Task4DatasetSyncError) as captured:
        _sync()

    assert captured.value.code == "example_set_mismatch"
    assert all(method == "GET" for method, _, _ in fake_server.requests)


def test_one_owned_safe_drift_is_updated_then_read_back(
    fake_server: _FakeLangSmithDatasetServer,
) -> None:
    _sync()
    example_id = str(load_task4_pilot_manifest().examples[0].id)
    outputs = cast(dict[str, object], fake_server.examples[example_id]["outputs"])
    outputs["expected_final_status"] = "human_review"
    request_count = len(fake_server.requests)

    receipt = _sync()
    mutations = [
        (method, path)
        for method, path, _ in fake_server.requests[request_count:]
        if method in {"POST", "PATCH"}
    ]

    assert receipt.examples_created == 0
    assert receipt.examples_updated == 1
    assert receipt.examples_unchanged == 2
    assert mutations == [("PATCH", f"/examples/{example_id}")]
    assert fake_server.examples[example_id]["outputs"] == (
        load_task4_pilot_manifest().examples[0].model_dump(mode="json")["outputs"]
    )


def test_incompatible_dataset_stops_before_example_access_or_mutation(
    fake_server: _FakeLangSmithDatasetServer,
) -> None:
    _sync()
    assert fake_server.dataset is not None
    fake_server.dataset["description"] = "foreign-contract"
    fake_server.requests.clear()

    with pytest.raises(Task4DatasetSyncError) as captured:
        _sync()

    assert captured.value.code == "dataset_contract_mismatch"
    assert str(captured.value) == "dataset_contract_mismatch"
    assert [(method, path) for method, path, _ in fake_server.requests] == [
        ("GET", "/datasets")
    ]


def test_unexpected_fourth_example_fails_without_delete_or_mutation(
    fake_server: _FakeLangSmithDatasetServer,
) -> None:
    _sync()
    foreign_id = str(uuid4())
    template = deepcopy(next(iter(fake_server.examples.values())))
    template["id"] = foreign_id
    template["inputs"] = {"case_id": "FOREIGN"}
    fake_server.examples[foreign_id] = template
    fake_server.requests.clear()

    with pytest.raises(Task4DatasetSyncError) as captured:
        _sync()

    assert captured.value.code == "example_set_mismatch"
    assert len(fake_server.examples) == 4
    assert all(
        method == "GET" for method, _, _ in fake_server.requests
    )


def test_existing_attachment_indicator_fails_before_mutation(
    fake_server: _FakeLangSmithDatasetServer,
) -> None:
    _sync()
    example = next(iter(fake_server.examples.values()))
    example["attachment_urls"] = {
        "unapproved": {"presigned_url": PRIVATE_SENTINEL}
    }
    fake_server.requests.clear()

    with pytest.raises(Task4DatasetSyncError) as captured:
        _sync()

    assert captured.value.code == "example_set_mismatch"
    assert all(method == "GET" for method, _, _ in fake_server.requests)
    assert PRIVATE_SENTINEL not in str(captured.value)


def test_readback_corruption_prevents_success(
    fake_server: _FakeLangSmithDatasetServer,
) -> None:
    fake_server.corrupt_final_example_read = True

    with pytest.raises(Task4DatasetSyncError) as captured:
        _sync()

    assert captured.value.code == "verification_failed"


@pytest.mark.parametrize(
    ("status_code", "expected_code"),
    (
        (401, "authentication_failed"),
        (403, "authentication_failed"),
        (429, "rate_limited"),
        (503, "service_unavailable"),
    ),
)
def test_remote_errors_are_closed_and_do_not_echo_response_text(
    fake_server: _FakeLangSmithDatasetServer,
    status_code: int,
    expected_code: str,
) -> None:
    fake_server.fail_status = status_code

    with pytest.raises(Task4DatasetSyncError) as captured:
        _sync()

    assert captured.value.code == expected_code
    assert str(captured.value) == expected_code
    assert PRIVATE_SENTINEL not in str(captured.value)


def test_bad_read_response_and_rejected_write_have_distinct_closed_codes(
    fake_server: _FakeLangSmithDatasetServer,
) -> None:
    fake_server.fail_status = 400
    with pytest.raises(Task4DatasetSyncError) as read_failure:
        _sync()
    assert read_failure.value.code == "response_invalid"

    fake_server.fail_status = None
    _sync()
    example_id = str(load_task4_pilot_manifest().examples[0].id)
    outputs = cast(dict[str, object], fake_server.examples[example_id]["outputs"])
    outputs["expected_final_status"] = "human_review"
    fake_server.fail_route = (
        "PATCH",
        f"/examples/{example_id}",
        422,
    )
    with pytest.raises(Task4DatasetSyncError) as write_failure:
        _sync()
    assert write_failure.value.code == "write_failed"
    assert PRIVATE_SENTINEL not in str(write_failure.value)


def test_transport_rejection_through_sdk_keeps_transport_code(
    fake_server: _FakeLangSmithDatasetServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _Task4DatasetOnlySession,
        "_allowed_route",
        lambda *args, **kwargs: False,
    )

    with pytest.raises(Task4DatasetSyncError) as captured:
        _sync()

    assert captured.value.code == "transport_rejected"
    assert fake_server.requests == []


def test_timeout_is_closed_and_non_echoing(
    fake_server: _FakeLangSmithDatasetServer,
) -> None:
    fake_server.raise_timeout = True

    with pytest.raises(Task4DatasetSyncError) as captured:
        _sync()

    assert captured.value.code == "connection_timeout"
    assert PRIVATE_SENTINEL not in str(captured.value)


def test_partial_example_write_recovers_by_deterministic_readback(
    fake_server: _FakeLangSmithDatasetServer,
) -> None:
    fake_server.fail_example_post_at = 2

    with pytest.raises(Task4DatasetSyncError) as captured:
        _sync()

    assert captured.value.code == "service_unavailable"
    assert len(fake_server.examples) == 1

    fake_server.fail_example_post_at = None
    recovered = _sync()

    assert recovered.dataset_created is False
    assert recovered.examples_created == 2
    assert recovered.examples_updated == 0
    assert recovered.examples_unchanged == 1
    assert recovered.verified_example_count == 3


def test_transport_rejects_traces_feedback_deletes_and_alternate_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = load_task4_pilot_manifest()
    session = _Task4DatasetOnlySession(manifest)
    monkeypatch.setattr(
        Session,
        "send",
        lambda *args, **kwargs: pytest.fail("rejected traffic reached network"),
    )
    unsafe = (
        Request("POST", f"{LANGSMITH_EVALUATION_API_URL}/runs", json={}).prepare(),
        Request("POST", f"{LANGSMITH_EVALUATION_API_URL}/feedback", json={}).prepare(),
        Request("DELETE", f"{LANGSMITH_EVALUATION_API_URL}/datasets").prepare(),
        Request("GET", "https://example.com/datasets").prepare(),
    )

    for request in unsafe:
        with pytest.raises(RuntimeError, match="task4_dataset_transport_rejected_request"):
            session.send(request, allow_redirects=False)


def test_wire_payload_contains_only_safe_example_contract(
    fake_server: _FakeLangSmithDatasetServer,
) -> None:
    _sync()
    example_bodies = [
        body
        for method, path, body in fake_server.requests
        if method in {"POST", "PATCH"} and path.startswith("/examples")
    ]

    assert len(example_bodies) == 3
    serialized = json.dumps(example_bodies, sort_keys=True)
    assert PRIVATE_SENTINEL not in serialized
    for body in example_bodies:
        assert isinstance(body, dict)
        assert set(body) == {
            "created_at",
            "dataset_id",
            "id",
            "inputs",
            "metadata",
            "outputs",
        }
        assert set(body["inputs"]) == {"case_id"}
        assert {
            "attachments",
            "source_run_id",
            "use_source_run_io",
            "use_source_run_attachments",
        }.isdisjoint(body)
    paths = {path for _, path, _ in fake_server.requests}
    assert all(
        forbidden not in path
        for path in paths
        for forbidden in ("/runs", "/feedback", "/sessions", "/info")
    )


def test_command_maps_missing_configuration_without_constructing_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        command_module,
        "synchronize_task4_pilot_dataset",
        lambda **kwargs: pytest.fail("missing credentials must stop before sync"),
    )

    result = run_task4_pilot_dataset_sync({})

    assert result.status == "configuration_missing"
    assert result.exit_code == 2
    assert result.dataset_id is None


def test_command_prints_only_closed_result(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = Task4DatasetCommandResult(
        status="synchronized",
        exit_code=0,
        dataset_id=DATASET_ID,
        dataset_created=True,
        examples_created=3,
        examples_updated=0,
        examples_unchanged=0,
        verified_example_count=3,
    )
    monkeypatch.setattr(
        command_module,
        "run_task4_pilot_dataset_sync",
        lambda: result,
    )

    exit_code = main([])
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert output == result.model_dump(mode="json", exclude_none=True)
    assert PRIVATE_SENTINEL not in json.dumps(output)


def test_module_entrypoint_rejects_real_process_arguments_before_sync(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        command_module.sys,
        "argv",
        ["sync_pilot_dataset", "--unexpected"],
    )
    monkeypatch.setattr(
        command_module,
        "run_task4_pilot_dataset_sync",
        lambda: pytest.fail("unexpected arguments must stop before sync"),
    )

    exit_code = main()
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 2
    assert output["status"] == "configuration_invalid"
    assert output["exit_code"] == 2


def test_manifest_failure_is_closed_before_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    del tmp_path
    monkeypatch.setattr(
        command_module,
        "load_task4_pilot_manifest",
        lambda: (_ for _ in ()).throw(
            command_module.Task4PilotDatasetError("case_invalid")
        ),
    )
    monkeypatch.setattr(
        command_module,
        "load_langsmith_eval_settings",
        lambda *args, **kwargs: pytest.fail("invalid manifest must stop first"),
    )

    result = run_task4_pilot_dataset_sync({})

    assert result.status == "manifest_invalid"
    assert result.exit_code == 2
