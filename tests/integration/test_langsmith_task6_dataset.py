"""Task 6B migrates the pilot dataset to one safe, tagged 40-case version.

These tests exercise the real LangSmith adapter through its sealed HTTP
transport while replacing only the remote service.  They deliberately do not
run the reviewer, tracing, feedback, or an annotation workflow.
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from typing import cast
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import pytest
from pydantic import SecretStr
from requests import PreparedRequest, Request, Response, Session

from financial_reviewer.evals import langsmith_runtime, pilot_target
from financial_reviewer.evals.golden_dataset import (
    TASK6_GOLDEN_CASE_IDS,
    Task6GoldenManifest,
    load_task6_golden_manifest,
)
from financial_reviewer.evals.langsmith_dataset import (
    _dataset_create_body as _task4_dataset_create_body,
)
from financial_reviewer.evals.langsmith_dataset import (
    _desired_example_payload as _task4_desired_example_payload,
)
from financial_reviewer.evals.langsmith_golden_dataset import (
    TASK6_GOLDEN_CANDIDATE_TAG,
    Task6GoldenDatasetSyncError,
    Task6GoldenDatasetSyncReceipt,
    _Task6GoldenDatasetOnlySession,
    _dataset_create_body as _task6_dataset_create_body,
    synchronize_task6_golden_dataset,
)
from financial_reviewer.evals.langsmith_runtime import (
    LANGSMITH_EVALUATION_API_URL,
    LangSmithEvalSettings,
)
from financial_reviewer.evals.pilot_dataset import (
    Task4PilotManifest,
    load_task4_pilot_manifest,
)
from financial_reviewer.orchestration.income_review import (
    IncomeReviewOrchestrator,
)


DATASET_ID = UUID("72a86761-d93a-4c09-9154-c10f81000110")
_BASE_VERSION = datetime(2026, 9, 6, 12, 0, tzinfo=timezone.utc)
_PRIVATE_SENTINEL = "PRIVATE-DOCUMENT-MATERIAL-MUST-NOT-ESCAPE"
_TASK6_OWNER = "financial_reviewer.evals.task6"


def _settings() -> LangSmithEvalSettings:
    return LangSmithEvalSettings(
        api_url=LANGSMITH_EVALUATION_API_URL,
        api_key=SecretStr("lsv2_pt_task6-test-only"),
        workspace_id=UUID("ba4f8976-9111-4111-8111-111111111111"),
        project_name="financial-reviewer-week4-evals",
    )


def _response(
    request: PreparedRequest,
    payload: object,
    status: int = 200,
) -> Response:
    response = Response()
    response.status_code = status
    response.request = request
    response.headers["Content-Type"] = "application/json"
    response._content = json.dumps(payload, separators=(",", ":")).encode(
        "utf-8"
    )
    return response


def _task6_payload(example: object) -> dict[str, object]:
    return cast(
        dict[str, object],
        example.model_dump(mode="json", warnings="none"),
    )


class _FakeVersionedLangSmithServer:
    """Small version-aware service double for the approved Task 6 routes."""

    def __init__(self) -> None:
        self.dataset = self._dataset_record(_task4_dataset_create_body())
        self.examples: dict[str, dict[str, object]] = {}
        self.requests: list[
            tuple[str, str, dict[str, list[str]], object | None]
        ] = []
        self.tags: dict[str, str] = {}
        self.snapshots: dict[str, dict[str, dict[str, object]]] = {}
        self.version_counter = 0
        self.latest_as_of = _BASE_VERSION.isoformat()
        self.example_mutation_count = 0
        self.fail_example_mutation_at: int | None = None
        self.fail_dataset_patch_status: int | None = None
        self.corrupt_dataset_patch_readback = False
        self.corrupt_latest_snapshot_readback = False
        self.corrupt_tagged_readback = False
        self.inject_candidate_tag_on_second_read = False
        self.candidate_tag_read_count = 0

        predecessor = load_task4_pilot_manifest()
        for example in predecessor.examples:
            desired = _task4_desired_example_payload(example)
            body = {
                **desired,
                "dataset_id": str(DATASET_ID),
                "created_at": _BASE_VERSION.isoformat(),
            }
            record = self._example_record(body)
            self.examples[cast(str, record["id"])] = record
        self.snapshots[self.latest_as_of] = deepcopy(self.examples)

    @staticmethod
    def _dataset_record(body: dict[str, object]) -> dict[str, object]:
        extra = cast(dict[str, object], body["extra"])
        return {
            "id": str(DATASET_ID),
            "name": body["name"],
            "description": body["description"],
            "data_type": body["data_type"],
            "created_at": _BASE_VERSION.isoformat(),
            "modified_at": None,
            "inputs_schema_definition": body["inputs_schema_definition"],
            "outputs_schema_definition": body["outputs_schema_definition"],
            "metadata": deepcopy(extra["metadata"]),
        }

    @staticmethod
    def _example_record(body: dict[str, object]) -> dict[str, object]:
        metadata = deepcopy(body["metadata"])
        assert isinstance(metadata, dict)
        metadata["dataset_split"] = ["base"]
        return {
            "id": body["id"],
            "dataset_id": body["dataset_id"],
            "inputs": deepcopy(body["inputs"]),
            "outputs": deepcopy(body["outputs"]),
            "metadata": metadata,
            "created_at": body.get("created_at", _BASE_VERSION.isoformat()),
            "modified_at": None,
            "source_run_id": None,
            "attachment_urls": None,
        }

    def _record_version(self) -> None:
        self.version_counter += 1
        self.latest_as_of = (
            _BASE_VERSION + timedelta(microseconds=self.version_counter)
        ).isoformat()
        self.snapshots[self.latest_as_of] = deepcopy(self.examples)

    def _version_payload(self, tag: str) -> tuple[object, int]:
        if tag == "latest":
            tags = ["latest"]
            tags.extend(
                name
                for name, as_of in self.tags.items()
                if as_of == self.latest_as_of
            )
            return {"as_of": self.latest_as_of, "tags": tags}, 200
        if tag == TASK6_GOLDEN_CANDIDATE_TAG:
            self.candidate_tag_read_count += 1
            if (
                self.inject_candidate_tag_on_second_read
                and self.candidate_tag_read_count == 2
                and tag not in self.tags
            ):
                self.tags[tag] = self.latest_as_of
        as_of = self.tags.get(tag)
        if as_of is None:
            return {"detail": _PRIVATE_SENTINEL}, 404
        return {"as_of": as_of, "tags": [tag]}, 200

    def _read_examples(
        self,
        query: dict[str, list[str]],
    ) -> list[dict[str, object]]:
        as_of_values = query.get("as_of")
        if as_of_values:
            rows = list(deepcopy(self.snapshots.get(as_of_values[0], {})).values())
            tag_exists = TASK6_GOLDEN_CANDIDATE_TAG in self.tags
            if (
                self.corrupt_latest_snapshot_readback and not tag_exists
            ) or (self.corrupt_tagged_readback and tag_exists):
                rows = rows[:-1]
        else:
            rows = list(deepcopy(self.examples).values())
        rows.sort(key=lambda item: cast(str, item["id"]))
        offset = int(query["offset"][0])
        limit = int(query["limit"][0])
        return rows[offset : offset + limit]

    def send(
        self,
        session: Session,
        request: PreparedRequest,
        **kwargs: object,
    ) -> Response:
        del session, kwargs
        parsed = urlsplit(request.url or "")
        query = parse_qs(parsed.query)
        body = json.loads(request.body) if request.body else None
        method = request.method or ""
        self.requests.append(
            (method, parsed.path, deepcopy(query), deepcopy(body))
        )

        if method == "GET" and parsed.path == "/datasets":
            rows = (
                [deepcopy(self.dataset)]
                if query.get("name") == [self.dataset["name"]]
                else []
            )
            return _response(request, rows)

        if method == "PATCH" and parsed.path == f"/datasets/{DATASET_ID}":
            if self.fail_dataset_patch_status is not None:
                return _response(
                    request,
                    {"detail": _PRIVATE_SENTINEL},
                    self.fail_dataset_patch_status,
                )
            assert isinstance(body, dict)
            self.dataset["description"] = body["description"]
            self.dataset["inputs_schema_definition"] = deepcopy(
                body["inputs_schema_definition"]
            )
            self.dataset["outputs_schema_definition"] = deepcopy(
                body["outputs_schema_definition"]
            )
            self.dataset["metadata"] = deepcopy(body["metadata"])
            if self.corrupt_dataset_patch_readback:
                self.dataset["description"] = "corrupt-readback-contract"
            return _response(request, {})

        if method == "GET" and parsed.path == "/examples":
            return _response(request, self._read_examples(query))

        if method in {"POST", "PATCH"} and (
            parsed.path == "/examples"
            or parsed.path.startswith("/examples/")
        ):
            self.example_mutation_count += 1
            if self.example_mutation_count == self.fail_example_mutation_at:
                return _response(
                    request,
                    {"detail": _PRIVATE_SENTINEL},
                    503,
                )
            assert isinstance(body, dict)
            record = self._example_record(body)
            self.examples[cast(str, record["id"])] = record
            self._record_version()
            status = 201 if method == "POST" else 200
            return _response(request, {}, status)

        version_path = f"/datasets/{DATASET_ID}/version"
        if method == "GET" and parsed.path == version_path:
            payload, status = self._version_payload(query["tag"][0])
            return _response(request, payload, status)

        tag_path = f"/datasets/{DATASET_ID}/tags"
        if method == "PUT" and parsed.path == tag_path:
            assert isinstance(body, dict)
            as_of = cast(str, body["as_of"])
            tag = cast(str, body["tag"])
            if as_of not in self.snapshots:
                return _response(request, {"detail": _PRIVATE_SENTINEL}, 422)
            self.tags[tag] = as_of
            return _response(request, {})

        return _response(request, {"detail": "unhandled"}, 404)


@pytest.fixture
def fake_server(
    monkeypatch: pytest.MonkeyPatch,
) -> _FakeVersionedLangSmithServer:
    server = _FakeVersionedLangSmithServer()
    monkeypatch.setattr(
        Session,
        "send",
        lambda session, request, **kwargs: server.send(
            session,
            request,
            **kwargs,
        ),
    )
    return server


def _sync(
    manifest: Task6GoldenManifest | None = None,
) -> Task6GoldenDatasetSyncReceipt:
    return synchronize_task6_golden_dataset(
        settings=_settings(),
        manifest=manifest or load_task6_golden_manifest(),
    )


def _assert_exact_task6_snapshot(
    rows: dict[str, dict[str, object]],
    manifest: Task6GoldenManifest,
) -> None:
    assert len(rows) == 40
    assert set(rows) == {str(example.id) for example in manifest.examples}
    for example in manifest.examples:
        desired = _task6_payload(example)
        row = rows[str(example.id)]
        assert row["inputs"] == desired["inputs"]
        assert row["outputs"] == desired["outputs"]
        metadata = cast(dict[str, object], deepcopy(row["metadata"]))
        assert metadata.pop("dataset_split") == ["base"]
        assert metadata == desired["metadata"]
        assert row["source_run_id"] is None
        assert row["attachment_urls"] is None


def test_migrates_same_task4_dataset_to_exact_tagged_40_case_version(
    fake_server: _FakeVersionedLangSmithServer,
) -> None:
    manifest = load_task6_golden_manifest()
    predecessor_ids = {
        str(example.id) for example in load_task4_pilot_manifest().examples
    }

    receipt = _sync(manifest)

    assert receipt.dataset_id == DATASET_ID
    assert receipt.dataset_created is False
    assert receipt.examples_created == 37
    assert receipt.examples_updated == 3
    assert receipt.examples_unchanged == 0
    assert receipt.verified_example_count == 40
    assert receipt.version_tag == TASK6_GOLDEN_CANDIDATE_TAG
    assert receipt.version_tag_created is True
    assert receipt.version_as_of.isoformat() == fake_server.tags[
        TASK6_GOLDEN_CANDIDATE_TAG
    ]
    assert tuple(
        cast(str, fake_server.examples[str(example.id)]["inputs"]["case_id"])
        for example in manifest.examples
    ) == TASK6_GOLDEN_CASE_IDS
    _assert_exact_task6_snapshot(
        fake_server.snapshots[receipt.version_as_of.isoformat()],
        manifest,
    )

    task6_create = _task6_dataset_create_body()
    task6_extra = cast(dict[str, object], task6_create["extra"])
    expected_dataset_patch = {
        "description": task6_create["description"],
        "inputs_schema_definition": task6_create[
            "inputs_schema_definition"
        ],
        "outputs_schema_definition": task6_create[
            "outputs_schema_definition"
        ],
        "metadata": task6_extra["metadata"],
    }
    dataset_patch_indexes = [
        index
        for index, (method, path, _, body) in enumerate(fake_server.requests)
        if method == "PATCH" and path == f"/datasets/{DATASET_ID}"
        and body == expected_dataset_patch
    ]
    assert len(dataset_patch_indexes) == 1
    dataset_patch_index = dataset_patch_indexes[0]
    assert fake_server.requests[dataset_patch_index + 1][:2] == (
        "GET",
        "/datasets",
    )
    first_new_example_index = next(
        index
        for index, (method, path, _, _) in enumerate(fake_server.requests)
        if method == "POST" and path == "/examples"
    )
    assert dataset_patch_index + 1 < first_new_example_index
    assert fake_server.dataset["description"] == task6_create["description"]
    assert fake_server.dataset["inputs_schema_definition"] == task6_create[
        "inputs_schema_definition"
    ]
    assert fake_server.dataset["outputs_schema_definition"] == task6_create[
        "outputs_schema_definition"
    ]
    assert fake_server.dataset["metadata"] == task6_extra["metadata"]

    patch_ids = {
        path.removeprefix("/examples/")
        for method, path, _, _ in fake_server.requests
        if method == "PATCH" and path.startswith("/examples/")
    }
    assert patch_ids == predecessor_ids
    assert sum(
        method == "POST" and path == "/examples"
        for method, path, _, _ in fake_server.requests
    ) == 37
    assert sum(
        method == "PUT" and path.endswith("/tags")
        for method, path, _, _ in fake_server.requests
    ) == 1
    tag_put_index = next(
        index
        for index, (method, path, _, _) in enumerate(fake_server.requests)
        if method == "PUT" and path.endswith("/tags")
    )
    latest_version_index = next(
        index
        for index, (method, path, query, _) in enumerate(fake_server.requests)
        if method == "GET"
        and path == f"/datasets/{DATASET_ID}/version"
        and query.get("tag") == ["latest"]
    )
    latest_as_of = receipt.version_as_of.isoformat()
    assert fake_server.requests[latest_version_index + 1][:3] == (
        "GET",
        "/examples",
        {
            "dataset": [str(DATASET_ID)],
            "inline_s3_urls": ["false"],
            "select": ["attachment_urls", "outputs", "metadata"],
            "as_of": [latest_as_of],
            "limit": ["100"],
            "offset": ["0"],
        },
    )
    assert fake_server.requests[tag_put_index - 1][:3] == (
        "GET",
        f"/datasets/{DATASET_ID}/version",
        {"tag": [TASK6_GOLDEN_CANDIDATE_TAG]},
    )


@pytest.mark.parametrize(
    ("status", "expected_code"),
    ((422, "write_failed"), (503, "service_unavailable")),
)
def test_dataset_schema_patch_failure_stops_before_examples_or_tag(
    fake_server: _FakeVersionedLangSmithServer,
    status: int,
    expected_code: str,
) -> None:
    fake_server.fail_dataset_patch_status = status

    with pytest.raises(Task6GoldenDatasetSyncError) as captured:
        _sync()

    assert captured.value.code == expected_code
    assert str(captured.value) == expected_code
    assert _PRIVATE_SENTINEL not in str(captured.value)
    assert [
        (method, path)
        for method, path, _, _ in fake_server.requests
        if method == "PATCH" and path == f"/datasets/{DATASET_ID}"
    ] == [("PATCH", f"/datasets/{DATASET_ID}")]
    assert not any(
        path == "/examples" or path.startswith("/examples/")
        for method, path, _, _ in fake_server.requests
        if method in {"POST", "PATCH"}
    )
    assert not any(
        method == "PUT" and path.endswith("/tags")
        for method, path, _, _ in fake_server.requests
    )
    assert fake_server.example_mutation_count == 0
    assert fake_server.tags == {}


def test_dataset_schema_patch_readback_must_match_before_example_writes(
    fake_server: _FakeVersionedLangSmithServer,
) -> None:
    fake_server.corrupt_dataset_patch_readback = True

    with pytest.raises(Task6GoldenDatasetSyncError) as captured:
        _sync()

    assert captured.value.code == "verification_failed"
    dataset_patch_index = next(
        index
        for index, (method, path, _, _) in enumerate(fake_server.requests)
        if method == "PATCH" and path == f"/datasets/{DATASET_ID}"
    )
    assert fake_server.requests[dataset_patch_index + 1][:2] == (
        "GET",
        "/datasets",
    )
    assert fake_server.example_mutation_count == 0
    assert fake_server.tags == {}
    assert not any(
        method == "PUT" or path.startswith("/examples/")
        for method, path, _, _ in fake_server.requests[dataset_patch_index + 1 :]
    )


def test_idempotent_replay_reads_tagged_snapshot_without_any_write(
    fake_server: _FakeVersionedLangSmithServer,
) -> None:
    first = _sync()
    request_count = len(fake_server.requests)

    second = _sync()
    replay = fake_server.requests[request_count:]

    assert second.dataset_id == first.dataset_id
    assert second.version_as_of == first.version_as_of
    assert second.version_tag_created is False
    assert second.examples_created == 0
    assert second.examples_updated == 0
    assert second.examples_unchanged == 40
    assert second.verified_example_count == 40
    assert all(method == "GET" for method, _, _, _ in replay)
    assert [path for _, path, _, _ in replay] == [
        "/datasets",
        f"/datasets/{DATASET_ID}/version",
        "/examples",
    ]
    assert replay[-1][2]["as_of"] == [first.version_as_of.isoformat()]
    assert len(fake_server.examples) == 40


def test_partial_write_is_resumable_without_duplicates_or_deletes(
    fake_server: _FakeVersionedLangSmithServer,
) -> None:
    fake_server.fail_example_mutation_at = 5

    with pytest.raises(Task6GoldenDatasetSyncError) as captured:
        _sync()

    assert captured.value.code == "service_unavailable"
    assert str(captured.value) == "service_unavailable"
    assert _PRIVATE_SENTINEL not in str(captured.value)
    assert len(fake_server.examples) == 6
    assert sum(
        cast(dict[str, object], row["metadata"]).get("synchronization_owner")
        == _TASK6_OWNER
        for row in fake_server.examples.values()
    ) == 4

    fake_server.fail_example_mutation_at = None
    recovered = _sync()

    assert recovered.dataset_created is False
    assert recovered.examples_created == 34
    assert recovered.examples_updated == 2
    assert recovered.examples_unchanged == 4
    assert recovered.verified_example_count == 40
    assert len(fake_server.examples) == 40
    assert len(set(fake_server.examples)) == 40
    assert all(
        method != "DELETE" for method, _, _, _ in fake_server.requests
    )
    _assert_exact_task6_snapshot(
        fake_server.snapshots[recovered.version_as_of.isoformat()],
        load_task6_golden_manifest(),
    )


def test_corrupt_tagged_readback_prevents_success(
    fake_server: _FakeVersionedLangSmithServer,
) -> None:
    fake_server.corrupt_tagged_readback = True

    with pytest.raises(Task6GoldenDatasetSyncError) as captured:
        _sync()

    assert captured.value.code == "verification_failed"
    assert TASK6_GOLDEN_CANDIDATE_TAG in fake_server.tags


def test_latest_snapshot_is_verified_before_candidate_tag_write(
    fake_server: _FakeVersionedLangSmithServer,
) -> None:
    fake_server.corrupt_latest_snapshot_readback = True

    with pytest.raises(Task6GoldenDatasetSyncError) as captured:
        _sync()

    assert captured.value.code == "verification_failed"
    assert TASK6_GOLDEN_CANDIDATE_TAG not in fake_server.tags
    assert not any(
        method == "PUT" and path.endswith("/tags")
        for method, path, _, _ in fake_server.requests
    )


def test_competing_candidate_tag_is_verified_and_never_moved(
    fake_server: _FakeVersionedLangSmithServer,
) -> None:
    fake_server.inject_candidate_tag_on_second_read = True

    receipt = _sync()

    assert receipt.examples_created == 37
    assert receipt.examples_updated == 3
    assert receipt.examples_unchanged == 0
    assert receipt.version_tag_created is False
    assert fake_server.candidate_tag_read_count == 2
    assert fake_server.tags[TASK6_GOLDEN_CANDIDATE_TAG] == (
        receipt.version_as_of.isoformat()
    )
    assert not any(
        method == "PUT" and path.endswith("/tags")
        for method, path, _, _ in fake_server.requests
    )
    second_candidate_read_index = [
        index
        for index, (method, path, query, _) in enumerate(fake_server.requests)
        if method == "GET"
        and path == f"/datasets/{DATASET_ID}/version"
        and query.get("tag") == [TASK6_GOLDEN_CANDIDATE_TAG]
    ][1]
    assert fake_server.requests[second_candidate_read_index + 1][0:2] == (
        "GET",
        "/examples",
    )
    assert fake_server.requests[second_candidate_read_index + 1][2]["as_of"] == [
        receipt.version_as_of.isoformat()
    ]


def _all_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return {
            *(str(key) for key in value),
            *(
                nested
                for item in value.values()
                for nested in _all_keys(item)
            ),
        }
    if isinstance(value, list):
        return {
            nested for item in value for nested in _all_keys(item)
        }
    return set()


def test_wire_contract_excludes_private_fields_attachments_and_review_routes(
    fake_server: _FakeVersionedLangSmithServer,
) -> None:
    _sync()
    example_bodies = [
        body
        for method, path, _, body in fake_server.requests
        if method in {"POST", "PATCH"} and path.startswith("/examples")
    ]

    assert len(example_bodies) == 40
    forbidden_exact = {
        "attachments",
        "business_outcome",
        "execution_driver_json",
        "forbidden_literals",
        "golden_rationale",
        "historical_failure_id",
        "reviewed_at",
        "reviewed_by",
        "reviewer_notes",
        "risk_if_wrong",
        "source_run_id",
        "use_source_run_attachments",
        "use_source_run_io",
        "user_intent",
    }
    for body in example_bodies:
        assert isinstance(body, dict)
        expected = {"dataset_id", "id", "inputs", "metadata", "outputs"}
        if "created_at" in body:
            expected.add("created_at")
        assert set(body) == expected
        assert set(cast(dict[str, object], body["inputs"])) == {"case_id"}
        keys = _all_keys(body)
        assert forbidden_exact.isdisjoint(keys)
        assert not any(key.startswith("document_") for key in keys)

    serialized = json.dumps(example_bodies, sort_keys=True)
    assert _PRIVATE_SENTINEL not in serialized
    paths = {path for _, path, _, _ in fake_server.requests}
    assert all(
        forbidden not in path
        for path in paths
        for forbidden in (
            "/annotation-queues",
            "/annotation_queues",
            "/feedback",
            "/info",
            "/runs",
            "/sessions",
        )
    )


def test_transport_rejects_review_trace_delete_attachment_and_other_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = load_task6_golden_manifest()
    predecessor = load_task4_pilot_manifest()
    session = _Task6GoldenDatasetOnlySession(manifest, predecessor)
    session.authorize_dataset(DATASET_ID)
    monkeypatch.setattr(
        Session,
        "send",
        lambda *args, **kwargs: pytest.fail("rejected traffic reached network"),
    )
    first = _task6_payload(manifest.examples[0])
    unsafe = (
        Request("POST", f"{LANGSMITH_EVALUATION_API_URL}/runs", json={}).prepare(),
        Request(
            "POST",
            f"{LANGSMITH_EVALUATION_API_URL}/feedback",
            json={},
        ).prepare(),
        Request(
            "POST",
            f"{LANGSMITH_EVALUATION_API_URL}/annotation-queues",
            json={},
        ).prepare(),
        Request(
            "DELETE",
            f"{LANGSMITH_EVALUATION_API_URL}/datasets/{DATASET_ID}",
        ).prepare(),
        Request("GET", "https://example.com/datasets").prepare(),
        Request(
            "POST",
            f"{LANGSMITH_EVALUATION_API_URL}/examples",
            json={
                **first,
                "dataset_id": str(DATASET_ID),
                "created_at": _BASE_VERSION.isoformat(),
                "attachments": {"document": _PRIVATE_SENTINEL},
            },
        ).prepare(),
    )

    for request in unsafe:
        with pytest.raises(
            RuntimeError,
            match="task6_golden_dataset_transport_rejected_request",
        ):
            session.send(request, allow_redirects=False)


def test_dataset_sync_never_runs_reviewer_pilot_or_tracing(
    fake_server: _FakeVersionedLangSmithServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_call(*args: object, **kwargs: object) -> None:
        del args, kwargs
        pytest.fail("dataset synchronization crossed into execution")

    monkeypatch.setattr(IncomeReviewOrchestrator, "review", unexpected_call)
    monkeypatch.setattr(pilot_target, "run_task5_pilot", unexpected_call)
    monkeypatch.setattr(
        langsmith_runtime,
        "synthetic_evaluation_tracing",
        unexpected_call,
    )

    receipt = _sync()

    assert receipt.verified_example_count == 40
    paths = {path for _, path, _, _ in fake_server.requests}
    assert not any(
        forbidden in path
        for path in paths
        for forbidden in (
            "/annotation-queues",
            "/feedback",
            "/runs",
            "/sessions",
        )
    )
