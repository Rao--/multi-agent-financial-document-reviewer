"""Preserve Task 9 history and test the active release-candidate publisher.

The real local target supplies execution and evaluator evidence.  Only the
LangSmith client is replaced, so these tests exercise the production projection,
dataset-version binding, run verification, feedback, and command sequencing
without network access.
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, cast
from uuid import UUID, uuid5

import pytest
from langsmith.utils import LangSmithNotFoundError
from pydantic import SecretStr

from financial_reviewer.evals import langsmith_golden_experiment as experiment_module
from financial_reviewer.evals import (
    run_release_candidate_experiment as command_module,
)
from financial_reviewer.evals.golden_dataset import (
    TASK6_GOLDEN_CASE_IDS,
    TASK6_GOLDEN_DATASET_DESCRIPTION,
    TASK6_GOLDEN_DATASET_NAME,
    load_task6_golden_manifest,
)
from financial_reviewer.evals.golden_target import (
    Task6GoldenRunResult,
    run_task6_golden,
)
from financial_reviewer.evals.langsmith_golden_dataset import (
    TASK6_GOLDEN_CANDIDATE_TAG,
    _dataset_metadata,
    _input_schema,
    _output_schema,
)
from financial_reviewer.evals.langsmith_golden_experiment import (
    TASK9_EXPECTED_SPAN_COUNT,
    TASK9_EXPERIMENT_CONTRACT_VERSION,
    TASK9_EXPERIMENT_NAME,
    TASK9_RUN_FEEDBACK_KEYS,
    Task9GoldenExperimentError,
    _FEEDBACK_NAMESPACE as TASK9_FEEDBACK_NAMESPACE,
    _RUN_NAMESPACE as TASK9_RUN_NAMESPACE,
    run_task9_golden_experiment,
)
from financial_reviewer.evals.langsmith_release_candidate_experiment import (
    RELEASE_CANDIDATE_CONTRACT_VERSION,
    RELEASE_CANDIDATE_EXPECTED_SPAN_COUNT,
    RELEASE_CANDIDATE_EXPERIMENT_NAME,
    ReleaseCandidateExperimentError,
    run_release_candidate_experiment,
)
from financial_reviewer.evals.langsmith_pilot_experiment import (
    TASK5_EXPERIMENT_NAME,
    _FEEDBACK_NAMESPACE as TASK5_FEEDBACK_NAMESPACE,
    _RUN_NAMESPACE as TASK5_RUN_NAMESPACE,
)
from financial_reviewer.evals.langsmith_runtime import (
    LANGSMITH_EVALUATION_API_URL,
    LangSmithEvalSettings,
)
from financial_reviewer.local.telemetry import TraceStage


DATASET_ID = UUID("72a86761-d93a-4c09-9154-c10f81000110")
EXPERIMENT_ID = UUID("72a86761-d93a-4c09-9154-c10f81001010")
TENANT_ID = UUID("72a86761-d93a-4c09-9154-c10f81000001")
VERSION_AS_OF = datetime(2026, 9, 7, 12, 0, tzinfo=timezone.utc)
TEST_API_KEY = "lsv2_pt_task9-test-only-not-a-secret"

EXPECTED_SPAN_COUNTS = {
    **{f"FDR-E2E-HP-{index:03d}": 52 for index in range(1, 21)},
    **{f"FDR-E2E-EDGE-{index:03d}": 27 for index in range(1, 8)},
    "FDR-E2E-EDGE-008": 52,
    "FDR-E2E-EDGE-009": 52,
    "FDR-E2E-EDGE-010": 52,
    "FDR-E2E-EDGE-011": 24,
    "FDR-E2E-EDGE-012": 28,
    "FDR-E2E-KNOWN-001": 24,
    "FDR-E2E-KNOWN-002": 55,
    "FDR-E2E-KNOWN-003": 57,
    "FDR-E2E-KNOWN-004": 51,
    "FDR-E2E-KNOWN-005": 53,
    "FDR-E2E-KNOWN-006": 53,
    "FDR-E2E-ADV-001": 52,
    "FDR-E2E-ADV-002": 2,
}

EXPECTED_ZERO_FEEDBACK: set[tuple[str, str]] = set()


def _settings() -> LangSmithEvalSettings:
    return LangSmithEvalSettings(
        api_url=LANGSMITH_EVALUATION_API_URL,
        api_key=SecretStr(TEST_API_KEY),
        workspace_id=TENANT_ID,
        project_name="financial-reviewer-week4-evals",
    )


@pytest.fixture(scope="module")
def golden_run(tmp_path_factory: pytest.TempPathFactory) -> Task6GoldenRunResult:
    return run_task6_golden(
        runtime_root=tmp_path_factory.mktemp("release-candidate-local-golden")
    )


def _nested_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return {str(key) for key in value}.union(
            *(_nested_keys(item) for item in value.values())
        )
    if isinstance(value, (list, tuple)):
        return set().union(*(_nested_keys(item) for item in value))
    return set()


def _remote_run(run: dict[str, object]) -> SimpleNamespace:
    value = deepcopy(run)
    value.setdefault("parent_run_id", None)
    value.setdefault("reference_example_id", None)
    value.setdefault("error", None)
    value.setdefault("url", None)
    value["session_id"] = EXPERIMENT_ID
    return SimpleNamespace(**value)


class _FakeTask9LangSmithClient:
    """SDK-shaped service double for one immutable dataset-version experiment."""

    def __init__(
        self,
        *,
        corrupt_run_readback: bool = False,
        unsafe_identifier_readback: bool = False,
    ) -> None:
        manifest = load_task6_golden_manifest()
        self.dataset = SimpleNamespace(
            id=DATASET_ID,
            name=TASK6_GOLDEN_DATASET_NAME,
            description=TASK6_GOLDEN_DATASET_DESCRIPTION,
            data_type="kv",
            inputs_schema=_input_schema(),
            outputs_schema=_output_schema(),
            metadata=_dataset_metadata(),
        )
        self.examples = tuple(
            SimpleNamespace(
                id=example.id,
                dataset_id=DATASET_ID,
                inputs=example.inputs.model_dump(mode="json"),
                outputs=example.outputs.model_dump(mode="json"),
                metadata={
                    **example.metadata.model_dump(mode="json"),
                    "dataset_split": ["base"],
                },
            )
            for example in manifest.examples
        )
        self.project: SimpleNamespace | None = None
        self.runs: dict[UUID, dict[str, object]] = {}
        self.feedback: dict[UUID, SimpleNamespace] = {}
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.sleep_calls: list[float] = []
        self.corrupt_run_readback = corrupt_run_readback
        self.unsafe_identifier_readback = unsafe_identifier_readback

    def read_dataset(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("read_dataset", deepcopy(kwargs)))
        assert kwargs == {"dataset_name": TASK6_GOLDEN_DATASET_NAME}
        return self.dataset

    def read_dataset_version(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("read_dataset_version", deepcopy(kwargs)))
        assert kwargs.get("dataset_id") == DATASET_ID
        assert kwargs.get("tag") == TASK6_GOLDEN_CANDIDATE_TAG
        return SimpleNamespace(
            as_of=VERSION_AS_OF,
            tags=[TASK6_GOLDEN_CANDIDATE_TAG],
        )

    def list_examples(self, **kwargs: object) -> Iterator[SimpleNamespace]:
        self.calls.append(("list_examples", deepcopy(kwargs)))
        assert kwargs.get("dataset_id") == DATASET_ID
        assert kwargs.get("as_of") == VERSION_AS_OF
        assert kwargs.get("inline_s3_urls") is False
        assert kwargs.get("include_attachments") is False
        return iter(self.examples)

    def read_project(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("read_project", deepcopy(kwargs)))
        assert kwargs.get("project_name") == RELEASE_CANDIDATE_EXPERIMENT_NAME
        if self.project is None:
            raise LangSmithNotFoundError("synthetic project not found")
        return self.project

    def create_project(self, project_name: str, **kwargs: object) -> SimpleNamespace:
        payload = {"project_name": project_name, **deepcopy(kwargs)}
        self.calls.append(("create_project", payload))
        assert project_name == RELEASE_CANDIDATE_EXPERIMENT_NAME
        self.project = SimpleNamespace(
            id=EXPERIMENT_ID,
            name=project_name,
            tenant_id=TENANT_ID,
            reference_dataset_id=kwargs.get("reference_dataset_id"),
            description=kwargs.get("description"),
            extra={"metadata": deepcopy(kwargs.get("metadata"))},
            start_time=VERSION_AS_OF,
            end_time=None,
        )
        return self.project

    def batch_ingest_runs(
        self,
        create: list[dict[str, object]] | tuple[dict[str, object], ...] | None = None,
        update: object = None,
    ) -> None:
        assert update in (None, (), [])
        payload = list(create or ())
        self.calls.append(("batch_ingest_runs", {"create": deepcopy(payload)}))
        for run in payload:
            self.runs[UUID(str(run["id"]))] = deepcopy(run)

    def list_runs(self, **kwargs: object) -> Iterator[SimpleNamespace]:
        self.calls.append(("list_runs", deepcopy(kwargs)))
        assert kwargs.get("project_id") == EXPERIMENT_ID
        assert kwargs.get("start_time") == VERSION_AS_OF
        raw_ids = kwargs.get("run_ids")
        if raw_ids is None:
            limit = cast(int, kwargs.get("limit", 1))
            return iter(
                SimpleNamespace(id=run_id)
                for run_id in tuple(self.runs)[:limit]
            )
        requested = tuple(UUID(str(item)) for item in cast(object, raw_ids))
        assert 1 <= len(requested) <= 57
        rows = [deepcopy(self.runs[item]) for item in requested if item in self.runs]
        if self.corrupt_run_readback and rows:
            rows[-1]["name"] = "financial.income_review.final_gate.corrupt"
        if self.unsafe_identifier_readback:
            root = next(
                (row for row in rows if row.get("parent_run_id") is None),
                None,
            )
            if root is not None:
                outputs = cast(dict[str, object], root["outputs"])
                for section_name in ("observed", "evaluation"):
                    section = cast(dict[str, object], outputs[section_name])
                    section["source_trace_id"] = "f" * 32
        return iter(_remote_run(row) for row in rows)

    def read_feedback(self, feedback_id: object) -> SimpleNamespace:
        self.calls.append(("read_feedback", {"feedback_id": feedback_id}))
        key = UUID(str(feedback_id))
        if key not in self.feedback:
            raise LangSmithNotFoundError("synthetic feedback not found")
        return self.feedback[key]

    def list_feedback(self, **kwargs: object) -> Iterator[SimpleNamespace]:
        self.calls.append(("list_feedback", deepcopy(kwargs)))
        run_ids = {
            UUID(str(item)) for item in cast(tuple[object, ...], kwargs["run_ids"])
        }
        keys = set(cast(tuple[str, ...], kwargs["feedback_key"]))
        limit = cast(int, kwargs["limit"])
        rows = [
            item
            for item in self.feedback.values()
            if item.run_id is not None
            and UUID(str(item.run_id)) in run_ids
            and item.key in keys
        ]
        return iter(rows[:limit])

    def create_feedback(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("create_feedback", deepcopy(kwargs)))
        feedback_id = UUID(str(kwargs["feedback_id"]))
        record = SimpleNamespace(
            id=feedback_id,
            run_id=kwargs.get("run_id"),
            trace_id=kwargs.get("trace_id"),
            key=kwargs["key"],
            score=kwargs.get("score"),
            value=kwargs.get("value"),
            comment=kwargs.get("comment"),
            session_id=kwargs.get("session_id"),
            project_id=kwargs.get("project_id"),
        )
        self.feedback[feedback_id] = record
        return record

    def close(self, *, timeout: int = 0) -> None:
        self.calls.append(("close", {"timeout": timeout}))


def _install_fake(
    monkeypatch: pytest.MonkeyPatch,
    *,
    corrupt_run_readback: bool = False,
    unsafe_identifier_readback: bool = False,
) -> _FakeTask9LangSmithClient:
    client = _FakeTask9LangSmithClient(
        corrupt_run_readback=corrupt_run_readback,
        unsafe_identifier_readback=unsafe_identifier_readback,
    )
    monkeypatch.setattr(
        experiment_module,
        "_build_langsmith_client",
        lambda settings: client,
    )
    monkeypatch.setattr(
        experiment_module,
        "sleep",
        client.sleep_calls.append,
    )
    return client


def _root_runs(client: _FakeTask9LangSmithClient) -> tuple[dict[str, object], ...]:
    return tuple(
        run for run in client.runs.values() if run.get("parent_run_id") is None
    )


def test_task9_identity_and_span_contract_remain_immutable_history() -> None:
    assert TASK9_EXPERIMENT_NAME == "week4-identity-gate-v1"
    assert TASK9_EXPERIMENT_CONTRACT_VERSION == "task9-identity-gate-v1"
    assert TASK9_EXPECTED_SPAN_COUNT == 1787


def test_historical_task9_refuses_changed_production_trace_before_client(
    monkeypatch: pytest.MonkeyPatch,
    golden_run: Task6GoldenRunResult,
) -> None:
    client_builds = 0

    def reject_client(settings: object) -> None:
        del settings
        nonlocal client_builds
        client_builds += 1
        pytest.fail("historical Task 9 attempted a remote mutation")

    monkeypatch.setattr(experiment_module, "_build_langsmith_client", reject_client)

    with pytest.raises(Task9GoldenExperimentError) as captured:
        run_task9_golden_experiment(settings=_settings(), golden_run=golden_run)

    assert captured.value.code == "golden_invalid"
    assert client_builds == 0


def test_uploads_exact_release_candidate_with_safe_version_binding(
    monkeypatch: pytest.MonkeyPatch,
    golden_run: Task6GoldenRunResult,
) -> None:
    client = _install_fake(monkeypatch)

    receipt = run_release_candidate_experiment(
        settings=_settings(),
        golden_run=golden_run,
    )

    assert RELEASE_CANDIDATE_EXPERIMENT_NAME == "week4-release-candidate-v1"
    assert RELEASE_CANDIDATE_CONTRACT_VERSION == "week4-release-candidate-v1"
    assert RELEASE_CANDIDATE_EXPECTED_SPAN_COUNT == 1784
    assert receipt.status == "completed"
    assert receipt.experiment_id == EXPERIMENT_ID
    assert receipt.dataset_id == DATASET_ID
    assert receipt.evaluated_case_count == 40
    assert receipt.uploaded_case_count == 40
    assert receipt.uploaded_span_count == 1784
    assert receipt.verified_span_count == 1784
    assert receipt.run_feedback_count == 240
    assert receipt.project_feedback_count == 1
    assert receipt.quality_finding_count == 0
    assert receipt.false_release_count == 0

    roots = _root_runs(client)
    assert len(client.runs) == 1784
    assert len(roots) == 40
    assert tuple(root["inputs"]["case_id"] for root in roots) == TASK6_GOLDEN_CASE_IDS
    assert {
        UUID(str(root["reference_example_id"])) for root in roots
    } == {example.id for example in load_task6_golden_manifest().examples}
    assert all(
        root["session_name"] == RELEASE_CANDIDATE_EXPERIMENT_NAME
        for root in roots
    )
    assert {trace.case_id: trace.span_count for trace in receipt.traces} == (
        EXPECTED_SPAN_COUNTS
    )
    assert {trace.case_id: trace.verified_run_count for trace in receipt.traces} == (
        EXPECTED_SPAN_COUNTS
    )

    create_project = next(
        kwargs for name, kwargs in client.calls if name == "create_project"
    )
    assert create_project["num_examples"] == 40
    assert create_project["num_repetitions"] == 1
    assert tuple(create_project["evaluator_keys"]) == TASK9_RUN_FEEDBACK_KEYS
    metadata = cast(dict[str, object], create_project["metadata"])
    assert metadata["contract_version"] == RELEASE_CANDIDATE_CONTRACT_VERSION
    assert metadata["dataset_version_tag"] == TASK6_GOLDEN_CANDIDATE_TAG
    assert metadata["dataset_version_as_of"] == VERSION_AS_OF.isoformat()
    assert metadata["baseline_experiment_name"] == TASK9_EXPERIMENT_NAME
    assert any(name == "read_dataset_version" for name, _ in client.calls)
    assert any(
        name == "list_examples" and kwargs.get("as_of") == VERSION_AS_OF
        for name, kwargs in client.calls
    )

    run_queries = [
        kwargs for name, kwargs in client.calls if name == "list_runs"
    ]
    assert "run_ids" not in run_queries[0]
    assert run_queries[0]["select"] == ("id",)
    assert run_queries[0]["limit"] == 1
    targeted_run_queries = [
        kwargs for kwargs in run_queries if kwargs.get("run_ids") is not None
    ]
    assert [
        len(cast(tuple[object, ...], item["run_ids"]))
        for item in targeted_run_queries
    ] == list(EXPECTED_SPAN_COUNTS.values())
    assert all(item["start_time"] == VERSION_AS_OF for item in run_queries)
    assert client.sleep_calls == [1.5, *([1.1] * 40)]

    run_feedback = [
        kwargs
        for name, kwargs in client.calls
        if name == "create_feedback" and kwargs.get("run_id") is not None
    ]
    project_feedback = [
        kwargs
        for name, kwargs in client.calls
        if name == "create_feedback" and kwargs.get("project_id") is not None
    ]
    root_case_by_id = {
        UUID(str(root["id"])): cast(str, root["inputs"]["case_id"])
        for root in roots
    }
    assert len(run_feedback) == 240
    assert len(project_feedback) == 1
    assert project_feedback[0]["key"] == "false_release_count"
    assert project_feedback[0]["score"] == 0
    actual_zeros = {
        (root_case_by_id[UUID(str(item["run_id"]))], cast(str, item["key"]))
        for item in run_feedback
        if item["score"] == 0
    }
    assert actual_zeros == EXPECTED_ZERO_FEEDBACK
    assert sum(item["score"] == 1 for item in run_feedback) == 240
    assert all(
        {
            cast(str, item["key"])
            for item in run_feedback
            if UUID(str(item["run_id"])) == root_id
        }
        == set(TASK9_RUN_FEEDBACK_KEYS)
        for root_id in root_case_by_id
    )
    feedback_queries = [
        kwargs for name, kwargs in client.calls if name == "list_feedback"
    ]
    assert len(feedback_queries) == 2
    assert all(len(cast(tuple[object, ...], item["run_ids"])) == 40 for item in feedback_queries)
    assert all(item["feedback_key"] == TASK9_RUN_FEEDBACK_KEYS for item in feedback_queries)
    assert all(item["limit"] == 241 for item in feedback_queries)

    identity_ids = {f"FDR-E2E-EDGE-{index:03d}" for index in range(1, 8)}
    identity_roots = {
        cast(str, root["inputs"]["case_id"]): root
        for root in roots
        if root["inputs"]["case_id"] in identity_ids
    }
    assert set(identity_roots) == identity_ids
    forbidden_downstream_stages = {
        TraceStage.VERIFICATION_INPUT_ASSEMBLE.value,
        TraceStage.AGENT_2_VERIFICATION.value,
        TraceStage.AGENT_2_MODEL_DECISION.value,
        TraceStage.AGENT_2_MODEL_CALL.value,
        TraceStage.AGENT_2_EXECUTE_TOOL.value,
        TraceStage.AGENT_2_TOOL_CALL.value,
        TraceStage.CRITIC_INPUT_ASSEMBLE.value,
        TraceStage.AGENT_3_CRITIC.value,
        TraceStage.AGENT_3_MODEL_INITIAL.value,
        TraceStage.AGENT_3_MODEL_REPAIR.value,
    }
    for case_id, root in identity_roots.items():
        trace_id = UUID(str(root["trace_id"]))
        trace = [
            run
            for run in client.runs.values()
            if UUID(str(run["trace_id"])) == trace_id
        ]
        assert len(trace) == 27, case_id
        assert forbidden_downstream_stages.isdisjoint(
            {cast(str, run["name"]) for run in trace}
        )
        assert root["outputs"]["observed"]["final_reason_code"] == "identity_mismatch"

    wire = {
        "runs": tuple(client.runs.values()),
        "feedback": tuple(client.feedback.values()),
    }
    assert "current_baseline_gap_expected" not in _nested_keys(wire)
    assert {
        "document_1_text",
        "document_2_text",
        "employee_name",
        "employer_name",
        "employer_ein",
        "amount",
        "prompt",
        "raw_model_output",
        "chain_of_thought",
        "golden_rationale",
        "reviewed_by",
        "reviewer_notes",
        "attachments",
        "admission_attempt_id",
        "source_trace_id",
    }.isdisjoint(_nested_keys(wire))
    rendered = json.dumps(wire, default=str, sort_keys=True)
    assert TEST_API_KEY not in rendered

    release_root_ids = {UUID(str(root["id"])) for root in roots}
    task5_root_ids = {
        uuid5(TASK5_RUN_NAMESPACE, f"{TASK5_EXPERIMENT_NAME}:{case_id}")
        for case_id in (
            "FDR-E2E-HP-001",
            "FDR-E2E-EDGE-001",
            "FDR-E2E-EDGE-008",
        )
    }
    assert release_root_ids.isdisjoint(task5_root_ids)
    historical_task9_root_ids = {
        uuid5(TASK9_RUN_NAMESPACE, f"{TASK9_EXPERIMENT_NAME}:{case_id}")
        for case_id in TASK6_GOLDEN_CASE_IDS
    }
    assert release_root_ids.isdisjoint(historical_task9_root_ids)
    task5_feedback_ids = {
        uuid5(
            TASK5_FEEDBACK_NAMESPACE,
            f"{TASK5_EXPERIMENT_NAME}:{root_id}:{key}",
        )
        for root_id in task5_root_ids
        for key in TASK9_RUN_FEEDBACK_KEYS
    }
    assert set(client.feedback).isdisjoint(task5_feedback_ids)
    historical_task9_feedback_ids = {
        uuid5(
            TASK9_FEEDBACK_NAMESPACE,
            f"{TASK9_EXPERIMENT_NAME}:{root_id}:{key}",
        )
        for root_id in historical_task9_root_ids
        for key in TASK9_RUN_FEEDBACK_KEYS
    }
    assert set(client.feedback).isdisjoint(historical_task9_feedback_ids)


def test_incomplete_or_corrupt_local_run_is_rejected_before_client(
    monkeypatch: pytest.MonkeyPatch,
    golden_run: Task6GoldenRunResult,
) -> None:
    client_builds = 0

    def reject_client(settings: object) -> None:
        del settings
        nonlocal client_builds
        client_builds += 1
        pytest.fail("invalid local evidence crossed the cloud boundary")

    monkeypatch.setattr(experiment_module, "_build_langsmith_client", reject_client)
    invalid_runs = (
        Task6GoldenRunResult.model_construct(
            status="incomplete",
            attempts=golden_run.attempts,
            cases=(),
            aggregate=None,
        ),
        Task6GoldenRunResult.model_construct(
            status="completed",
            attempts=golden_run.attempts,
            cases=golden_run.cases,
            aggregate=None,
        ),
    )

    for invalid in invalid_runs:
        with pytest.raises(ReleaseCandidateExperimentError) as captured:
            run_release_candidate_experiment(
                settings=_settings(),
                golden_run=invalid,
            )
        assert captured.value.code == "golden_invalid"

    assert client_builds == 0


def test_corrupt_run_readback_fails_before_feedback(
    monkeypatch: pytest.MonkeyPatch,
    golden_run: Task6GoldenRunResult,
) -> None:
    client = _install_fake(monkeypatch, corrupt_run_readback=True)

    with pytest.raises(ReleaseCandidateExperimentError) as captured:
        run_release_candidate_experiment(
            settings=_settings(),
            golden_run=golden_run,
        )

    assert captured.value.code == "verification_failed"
    assert any(name == "batch_ingest_runs" for name, _ in client.calls)
    assert not any(name == "create_feedback" for name, _ in client.calls)


def test_release_readback_rejects_local_correlation_identifiers(
    monkeypatch: pytest.MonkeyPatch,
    golden_run: Task6GoldenRunResult,
) -> None:
    client = _install_fake(monkeypatch, unsafe_identifier_readback=True)

    with pytest.raises(ReleaseCandidateExperimentError) as captured:
        run_release_candidate_experiment(
            settings=_settings(),
            golden_run=golden_run,
        )

    assert captured.value.code == "verification_failed"
    assert any(name == "batch_ingest_runs" for name, _ in client.calls)
    assert not any(name == "create_feedback" for name, _ in client.calls)


def test_idempotent_replay_reuses_runs_and_feedback_without_duplicates(
    monkeypatch: pytest.MonkeyPatch,
    golden_run: Task6GoldenRunResult,
) -> None:
    client = _install_fake(monkeypatch)
    first = run_release_candidate_experiment(
        settings=_settings(),
        golden_run=golden_run,
    )
    write_counts = {
        name: sum(call_name == name for call_name, _ in client.calls)
        for name in ("create_project", "batch_ingest_runs", "create_feedback")
    }

    second = run_release_candidate_experiment(
        settings=_settings(),
        golden_run=golden_run,
    )

    assert first.experiment_created is True
    assert second.experiment_created is False
    assert second.experiment_id == first.experiment_id
    assert second.uploaded_span_count == first.uploaded_span_count == 1784
    assert second.run_feedback_count == first.run_feedback_count == 240
    assert len(client.runs) == 1784
    assert len(client.feedback) == 241
    assert {
        name: sum(call_name == name for call_name, _ in client.calls)
        for name in write_counts
    } == write_counts
    second_run_queries = [
        kwargs
        for name, kwargs in client.calls
        if name == "list_runs"
    ][41:]
    assert len(second_run_queries) == 41
    assert "run_ids" not in second_run_queries[0]
    assert all(
        len(cast(tuple[object, ...], item["run_ids"])) <= 57
        for item in second_run_queries[1:]
    )


def test_existing_corrupt_project_fails_closed_without_new_writes(
    monkeypatch: pytest.MonkeyPatch,
    golden_run: Task6GoldenRunResult,
) -> None:
    client = _install_fake(monkeypatch)
    run_release_candidate_experiment(settings=_settings(), golden_run=golden_run)
    corrupt_run_id = next(iter(client.runs))
    client.runs[corrupt_run_id]["name"] = "corrupt.preexisting.run"
    expected_runs = deepcopy(client.runs)
    expected_feedback = deepcopy(client.feedback)
    call_count = len(client.calls)
    sleep_count = len(client.sleep_calls)

    with pytest.raises(ReleaseCandidateExperimentError) as captured:
        run_release_candidate_experiment(
            settings=_settings(),
            golden_run=golden_run,
        )

    assert captured.value.code == "verification_failed"
    replay_calls = client.calls[call_count:]
    assert not any(
        name in {"batch_ingest_runs", "create_feedback"}
        for name, _ in replay_calls
    )
    assert not any(
        name in {"list_feedback", "read_feedback"}
        for name, _ in replay_calls
    )
    assert client.runs == expected_runs
    assert client.feedback == expected_feedback
    replay_run_queries = [
        kwargs for name, kwargs in replay_calls if name == "list_runs"
    ]
    assert len(replay_run_queries) == 41
    assert "run_ids" not in replay_run_queries[0]
    assert client.sleep_calls[sleep_count:] == [1.1] * 40


def test_unexpected_same_scope_feedback_fails_closed_without_new_writes(
    monkeypatch: pytest.MonkeyPatch,
    golden_run: Task6GoldenRunResult,
) -> None:
    client = _install_fake(monkeypatch)
    run_release_candidate_experiment(settings=_settings(), golden_run=golden_run)
    root = next(
        run for run in client.runs.values() if run.get("parent_run_id") is None
    )
    foreign_id = UUID("72a86761-d93a-4c09-9154-c10f81000bad")
    client.feedback[foreign_id] = SimpleNamespace(
        id=foreign_id,
        run_id=root["id"],
        trace_id=root["trace_id"],
        key=TASK9_RUN_FEEDBACK_KEYS[0],
        score=1,
        value=None,
        comment=None,
        session_id=EXPERIMENT_ID,
        project_id=None,
    )
    expected_runs = deepcopy(client.runs)
    expected_feedback = deepcopy(client.feedback)
    call_count = len(client.calls)

    with pytest.raises(ReleaseCandidateExperimentError) as captured:
        run_release_candidate_experiment(
            settings=_settings(),
            golden_run=golden_run,
        )

    assert captured.value.code == "verification_failed"
    replay_calls = client.calls[call_count:]
    assert not any(
        name in {"batch_ingest_runs", "create_feedback"}
        for name, _ in replay_calls
    )
    assert client.runs == expected_runs
    assert client.feedback == expected_feedback


def test_cli_returns_one_sanitized_clean_success_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    golden_run: Task6GoldenRunResult,
) -> None:
    client = _install_fake(monkeypatch)
    receipt = run_release_candidate_experiment(
        settings=_settings(),
        golden_run=golden_run,
    )
    events: list[str] = []

    def local_run(*, runtime_root: Path) -> Task6GoldenRunResult:
        assert runtime_root == tmp_path
        events.append("forty_cases_evaluated_locally")
        return golden_run

    def cloud_run(**kwargs: object):
        assert events == ["forty_cases_evaluated_locally"]
        assert kwargs["golden_run"] is golden_run
        events.append("langsmith_boundary_opened")
        return receipt

    monkeypatch.setattr(
        command_module,
        "load_langsmith_eval_settings",
        lambda _: _settings(),
    )
    monkeypatch.setattr(command_module, "run_task6_golden", local_run)
    monkeypatch.setattr(
        command_module,
        "run_release_candidate_experiment",
        cloud_run,
    )

    result = command_module.run_release_candidate_experiment_command(
        {"LANGSMITH_API_KEY": TEST_API_KEY},
        runtime_root=tmp_path,
    )

    assert events == [
        "forty_cases_evaluated_locally",
        "langsmith_boundary_opened",
    ]
    assert result.status == "completed"
    assert result.exit_code == 0
    assert result.evaluated_case_count == 40
    assert result.uploaded_case_count == 40
    assert result.uploaded_span_count == 1784
    assert result.run_feedback_count == 240
    assert result.project_feedback_count == 1
    assert result.quality_failure_count == 0
    assert result.false_release_count == 0
    rendered = result.model_dump_json(exclude_none=True)
    assert TEST_API_KEY not in rendered
    assert {
        "cases",
        "spans",
        "outcome",
        "observed",
        "evaluation",
        "document_1_text",
        "document_2_text",
        "current_baseline_gap_expected",
    }.isdisjoint(_nested_keys(json.loads(rendered)))
