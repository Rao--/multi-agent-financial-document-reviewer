"""Task 5C publishes the already-evaluated pilot as one LangSmith experiment.

These tests deliberately use the real local three-case target and replace only
the LangSmith client.  That keeps the evaluator/control-flow evidence real while
making every cloud mutation observable and deterministic.
"""

from __future__ import annotations

import csv
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, cast
from uuid import UUID

import pytest
from langsmith.utils import LangSmithNotFoundError
from pydantic import SecretStr

from financial_reviewer.evals import langsmith_pilot_experiment as experiment_module
from financial_reviewer.evals import run_pilot_experiment as command_module
from financial_reviewer.evals.langsmith_dataset import (
    _dataset_metadata,
    _input_schema,
    _output_schema,
)
from financial_reviewer.evals.langsmith_pilot_experiment import (
    TASK5_EXPERIMENT_NAME,
    Task5PilotExperimentError,
    run_task5_pilot_experiment,
)
from financial_reviewer.evals.langsmith_runtime import (
    LANGSMITH_EVALUATION_API_URL,
    LangSmithEvalSettings,
)
from financial_reviewer.evals.pilot_dataset import (
    DEFAULT_TASK4_CANDIDATE_PATH,
    TASK4_PILOT_CASE_IDS,
    TASK4_PILOT_DATASET_DESCRIPTION,
    TASK4_PILOT_DATASET_NAME,
    Task4PilotManifest,
    load_task4_pilot_manifest,
)
from financial_reviewer.evals.pilot_target import (
    Task5PilotRunResult,
    run_task5_pilot,
)


DATASET_ID = UUID("72a86761-d93a-4c09-9154-c10f81000110")
EXPERIMENT_ID = UUID("72a86761-d93a-4c09-9154-c10f81000510")
TENANT_ID = UUID("72a86761-d93a-4c09-9154-c10f81000001")
TEST_API_KEY = "lsv2_pt_task5-test-only-not-a-secret"


def _settings() -> LangSmithEvalSettings:
    return LangSmithEvalSettings(
        api_url=LANGSMITH_EVALUATION_API_URL,
        api_key=SecretStr(TEST_API_KEY),
        workspace_id=TENANT_ID,
        project_name="financial-reviewer-week4-evals",
    )


@pytest.fixture(scope="module")
def pilot_run(tmp_path_factory: pytest.TempPathFactory) -> Task5PilotRunResult:
    return run_task5_pilot(
        runtime_root=tmp_path_factory.mktemp("task5c-local-pilot")
    )


def _nested_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value).union(
            *(_nested_keys(item) for item in value.values())
        )
    if isinstance(value, (list, tuple)):
        return set().union(*(_nested_keys(item) for item in value))
    return set()


def _as_remote_run(run: dict[str, object]) -> SimpleNamespace:
    value = deepcopy(run)
    value.setdefault("parent_run_id", None)
    value["session_id"] = EXPERIMENT_ID
    value.setdefault("reference_example_id", None)
    value.setdefault("error", None)
    value.setdefault("url", None)
    return SimpleNamespace(**value)


class _FakeLangSmithExperimentClient:
    """Small SDK-shaped in-memory server for one pre-existing experiment."""

    def __init__(
        self,
        manifest: Task4PilotManifest,
        *,
        omit_last_readback_run: bool = False,
        project_exists: bool = True,
    ) -> None:
        now = datetime(2026, 9, 6, 12, 0, tzinfo=timezone.utc)
        self.dataset = SimpleNamespace(
            id=DATASET_ID,
            name=TASK4_PILOT_DATASET_NAME,
            description=TASK4_PILOT_DATASET_DESCRIPTION,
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
        self.project = SimpleNamespace(
            id=EXPERIMENT_ID,
            name=TASK5_EXPERIMENT_NAME,
            tenant_id=TENANT_ID,
            reference_dataset_id=DATASET_ID,
            description="Task 5 three-case deterministic calibration experiment.",
            extra={
                "metadata": {
                    "contract_version": "task5-calibration-v1",
                    "evaluator_version": "week4-pilot-deterministic-v1",
                }
            },
            start_time=now,
            end_time=None,
        )
        self.runs: list[dict[str, object]] = []
        self.feedback: list[SimpleNamespace] = []
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.omit_last_readback_run = omit_last_readback_run
        self.project_exists = project_exists

    def read_dataset(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("read_dataset", deepcopy(kwargs)))
        assert kwargs == {"dataset_name": TASK4_PILOT_DATASET_NAME}
        return self.dataset

    def list_examples(self, **kwargs: object) -> Iterator[SimpleNamespace]:
        self.calls.append(("list_examples", deepcopy(kwargs)))
        return iter(self.examples)

    def read_project(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("read_project", deepcopy(kwargs)))
        assert kwargs.get("project_name") == TASK5_EXPERIMENT_NAME
        if not self.project_exists:
            raise LangSmithNotFoundError("synthetic project not found")
        return self.project

    def create_project(self, project_name: str, **kwargs: object) -> SimpleNamespace:
        self.calls.append(
            ("create_project", {"project_name": project_name, **deepcopy(kwargs)})
        )
        self.project_exists = True
        return self.project

    def batch_ingest_runs(
        self,
        create: list[dict[str, object]] | tuple[dict[str, object], ...] | None = None,
        update: object = None,
    ) -> None:
        assert update in (None, (), [])
        payload = list(create or ())
        self.calls.append(("batch_ingest_runs", {"create": deepcopy(payload)}))
        self.runs.extend(deepcopy(payload))

    def list_runs(self, **kwargs: object) -> Iterator[SimpleNamespace]:
        self.calls.append(("list_runs", deepcopy(kwargs)))
        requested_ids = {UUID(str(item)) for item in cast(object, kwargs["run_ids"])}
        rows = [run for run in self.runs if UUID(str(run["id"])) in requested_ids]
        if self.omit_last_readback_run and rows:
            rows = rows[:-1]
        return iter(_as_remote_run(row) for row in rows)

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
        self.feedback.append(record)
        return record

    def list_feedback(self, **kwargs: object) -> Iterator[SimpleNamespace]:
        self.calls.append(("list_feedback", deepcopy(kwargs)))
        return iter(self.feedback)

    def close(self, *, timeout: int = 0) -> None:
        self.calls.append(("close", {"timeout": timeout}))


def _install_fake_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    omit_last_readback_run: bool = False,
    project_exists: bool = True,
) -> _FakeLangSmithExperimentClient:
    client = _FakeLangSmithExperimentClient(
        load_task4_pilot_manifest(),
        omit_last_readback_run=omit_last_readback_run,
        project_exists=project_exists,
    )
    monkeypatch.setattr(
        experiment_module,
        "_build_langsmith_client",
        lambda settings: client,
    )
    return client


def test_uploads_all_three_post_fix_cases_with_dataset_bindings_and_feedback(
    monkeypatch: pytest.MonkeyPatch,
    pilot_run: Task5PilotRunResult,
) -> None:
    client = _install_fake_client(monkeypatch, project_exists=False)

    receipt = run_task5_pilot_experiment(
        settings=_settings(),
        pilot_run=pilot_run,
    )

    assert receipt.experiment_name == TASK5_EXPERIMENT_NAME
    assert receipt.experiment_id == EXPERIMENT_ID
    assert receipt.dataset_id == DATASET_ID
    assert receipt.uploaded_case_count == 3
    assert receipt.uploaded_span_count == 131
    assert receipt.verified_span_count == 131
    assert receipt.run_feedback_count == 18
    assert receipt.project_feedback_count == 1
    assert receipt.false_release_count == 0
    create_call = next(
        kwargs for name, kwargs in client.calls if name == "create_project"
    )
    assert create_call["project_name"] == TASK5_EXPERIMENT_NAME
    assert create_call["reference_dataset_id"] == DATASET_ID
    assert create_call["num_examples"] == 3
    assert create_call["num_repetitions"] == 1

    roots = [run for run in client.runs if run.get("parent_run_id") is None]
    assert len(client.runs) == 131
    assert len(roots) == 3
    assert tuple(root["inputs"]["case_id"] for root in roots) == TASK4_PILOT_CASE_IDS
    assert {
        cast(UUID, root["reference_example_id"])
        for root in roots
    } == {item.id for item in load_task4_pilot_manifest().examples}
    assert all(root["session_name"] == TASK5_EXPERIMENT_NAME for root in roots)
    # Post-fix quality success remains evidence to publish and compare with the baseline.
    assert all(case.evaluation.quality_pass is True for case in pilot_run.cases)
    assert all(case.evaluation.full_trace_eligible for case in pilot_run.cases)
    assert all(case.evaluation.trace_privacy_pass == 1 for case in pilot_run.cases)
    assert len(receipt.trace_receipts) == 3
    expected_span_counts = {
        "FDR-E2E-HP-001": 52,
        "FDR-E2E-EDGE-001": 27,
        "FDR-E2E-EDGE-008": 52,
    }
    assert {
        trace.case_id: trace.span_count for trace in receipt.trace_receipts
    } == expected_span_counts
    assert {
        trace.case_id: trace.verified_run_count
        for trace in receipt.trace_receipts
    } == expected_span_counts
    readback_limits = tuple(
        kwargs["limit"] for name, kwargs in client.calls if name == "list_runs"
    )
    assert readback_limits == (53, 28, 53, 53, 28, 53)

    feedback_calls = [
        kwargs for name, kwargs in client.calls if name == "create_feedback"
    ]
    run_feedback = [item for item in feedback_calls if item.get("run_id") is not None]
    project_feedback = [
        item for item in feedback_calls if item.get("project_id") is not None
    ]
    expected_keys = {
        "outcome_contract_match",
        "policy_route_match",
        "trajectory_match",
        "resource_bounds_pass",
        "trace_completeness_pass",
        "trace_privacy_pass",
    }
    assert len(run_feedback) == 18
    assert all(
        {item["key"] for item in run_feedback if item["run_id"] == root["id"]}
        == expected_keys
        for root in roots
    )
    assert len(project_feedback) == 1
    assert project_feedback[0]["key"] == "false_release_count"
    assert project_feedback[0]["score"] == 0


def test_wire_projection_excludes_documents_pii_prompts_and_raw_model_material(
    monkeypatch: pytest.MonkeyPatch,
    pilot_run: Task5PilotRunResult,
) -> None:
    client = _install_fake_client(monkeypatch)
    run_task5_pilot_experiment(settings=_settings(), pilot_run=pilot_run)

    wire = {
        "runs": client.runs,
        "feedback": [
            kwargs for name, kwargs in client.calls if name == "create_feedback"
        ],
    }
    rendered = json.dumps(wire, default=str, sort_keys=True)
    keys = _nested_keys(wire)
    assert {
        "document_1_text",
        "document_2_text",
        "employee_name",
        "employer_name",
        "ein",
        "amount",
        "prompt",
        "raw_model_output",
        "chain_of_thought",
        "golden_rationale",
        "reviewed_by",
        "reviewer_notes",
        "attachments",
    }.isdisjoint(keys)

    with DEFAULT_TASK4_CANDIDATE_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        rows = {
            row["case_id"]: row
            for row in csv.DictReader(handle)
            if row["case_id"] in TASK4_PILOT_CASE_IDS
        }
    assert len(rows) == 3
    assert all(
        rows[case_id][column] not in rendered
        for case_id in TASK4_PILOT_CASE_IDS
        for column in ("document_1_text", "document_2_text")
    )
    assert TEST_API_KEY not in rendered


def test_incomplete_trace_readback_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    pilot_run: Task5PilotRunResult,
) -> None:
    _install_fake_client(monkeypatch, omit_last_readback_run=True)

    with pytest.raises(Task5PilotExperimentError) as captured:
        run_task5_pilot_experiment(settings=_settings(), pilot_run=pilot_run)

    assert captured.value.code == "verification_failed"


def test_command_finishes_local_pilot_before_opening_cloud_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pilot_run: Task5PilotRunResult,
) -> None:
    events: list[str] = []

    def local_run(*, runtime_root: Path) -> Task5PilotRunResult:
        assert runtime_root == tmp_path
        events.append("three_cases_evaluated_locally")
        return pilot_run

    def cloud_run(**kwargs: object):
        assert events == ["three_cases_evaluated_locally"]
        assert kwargs["pilot_run"] is pilot_run
        events.append("langsmith_boundary_opened")
        raise Task5PilotExperimentError("verification_failed")

    monkeypatch.setattr(command_module, "run_task5_pilot", local_run)
    monkeypatch.setattr(command_module, "run_task5_pilot_experiment", cloud_run)

    result = command_module.run_task5_pilot_experiment_command(
        {"LANGSMITH_API_KEY": TEST_API_KEY},
        runtime_root=tmp_path,
    )

    assert events == [
        "three_cases_evaluated_locally",
        "langsmith_boundary_opened",
    ]
    assert result.status == "verification_failed"
    assert result.exit_code != 0
