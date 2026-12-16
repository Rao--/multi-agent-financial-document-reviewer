"""Task 2 tests for one sanitized local-review trace and no dataset upload."""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

from langsmith import Client as RealLangSmithClient
from langsmith.run_helpers import get_tracing_context
import pytest
from requests import Request, Session

from financial_reviewer.agents.agent2_verification import (
    DecisionAction,
    InvalidToolDecisionError,
    InvalidToolDecisionReason,
    ProviderToolDecisionModel,
    VerificationDecisionContext,
    VerificationFailureCode,
    VerificationStatus,
    VerificationToolDecision,
    VerificationToolName,
)
from financial_reviewer.agents.agent3_critic import (
    CriticDecision,
    CriticDecisionContext,
    CriticDisposition,
    CriticFailureCode,
    InvalidCriticDecisionError,
    InvalidCriticDecisionReason,
    ProviderCriticDecisionModel,
    CriticReasonCode,
    CriticStatus,
)
from financial_reviewer.evals import langsmith_trace as trace_module
from financial_reviewer.evals import run_one_case as runner_module
from financial_reviewer.evals.case_loader import (
    DEFAULT_TASK2_CANDIDATE_PATH,
    TASK2_CASE_ID,
    Task2CaseLoadError,
    Task2EvaluationCase,
    _load_task2_case_from_path,
    load_task2_case,
)
from financial_reviewer.evals.langsmith_runtime import LangSmithEvalSettings
from financial_reviewer.evals.langsmith_trace import (
    TASK2_AGENT2_FAILURE_SPAN_COUNT,
    TASK2_EXPECTED_SPAN_COUNT,
    TASK3_AGENT2_FAILURE_SPAN_COUNT,
    TASK3_CRITIC_REPAIR_SPAN_COUNT,
    TASK3_EXPECTED_SPAN_COUNT,
    BufferedSanitizedTraceSink,
    Task2TraceError,
    Task2TraceProjection,
    Task2TraceReceipt,
    project_task2_trace,
)
from financial_reviewer.evals.run_one_case import run_task2_one_case
from financial_reviewer.evals.trace_evaluation import (
    Task2PreUploadQualityResult,
    TraceAdmissionRecord,
    assess_task2_trace_admission,
)
from financial_reviewer.foundation.config import LocalStorageSettings
from financial_reviewer.foundation.handoffs import (
    CriticHandoffFailureCode,
    VerificationHandoffFailureCode,
)
from financial_reviewer.foundation.schemas import (
    DocumentType,
    FailureCode,
    WorkflowStatus,
)
from financial_reviewer.local.telemetry import (
    SanitizedTraceCause,
    SanitizedTraceDetails,
    SanitizedTraceSpan,
    TraceCauseKind,
    TraceOperationKind,
    TraceSpanOutcome,
    TraceStage,
    operation_kind_for_stage,
)
from financial_reviewer.orchestration.income_review import (
    IncomeReviewOutcome,
    IncomeReviewFailureCode,
    IncomeReviewReasonCode,
)
from tests.integration.test_verification_workflow import (
    _install_compatible_critic_decisions,
    _install_happy_decisions,
    _next_happy_decision,
)


TEST_API_KEY = "lsv2_pt_task2-test-only-not-a-secret"
PRIVACY_SENTINEL = "SYNTHETIC PERSON MUST NEVER REACH LANGSMITH"


def _successful_outcome() -> IncomeReviewOutcome:
    return IncomeReviewOutcome(
        status=WorkflowStatus.RELEASED,
        release_allowed=True,
        final_reason_code=IncomeReviewReasonCode.CONSISTENT_INCOME_GROUNDED,
        document_types=(DocumentType.PAY_STUB, DocumentType.TAX_FORM),
        verification_status=VerificationStatus.CONSISTENT,
        critic_status=CriticStatus.COMPLETED,
        critic_disposition=CriticDisposition.GROUNDED,
        critic_reason_code=CriticReasonCode.EVIDENCE_CONSISTENT,
        tool_call_count=3,
        invalid_decision_count=0,
        critic_attempt_count=1,
        critic_repair_count=0,
    )


def _agent2_failure_outcome() -> IncomeReviewOutcome:
    return IncomeReviewOutcome(
        status=WorkflowStatus.HUMAN_REVIEW,
        release_allowed=False,
        final_reason_code=IncomeReviewReasonCode.PROCESSING_FAILURE,
        failure_code=IncomeReviewFailureCode.VERIFICATION_FAILED,
        document_types=(DocumentType.PAY_STUB, DocumentType.TAX_FORM),
        verification_status=VerificationStatus.FAILED,
        verification_failure_code=VerificationFailureCode.INVALID_MODEL_DECISION,
        tool_call_count=1,
        invalid_decision_count=2,
        critic_attempt_count=0,
        critic_repair_count=0,
    )


def _task2_spans() -> tuple[SanitizedTraceSpan, ...]:
    """Build the production 31-span topology in intentionally reversed order."""

    base = datetime(2026, 9, 5, 12, 0, tzinfo=timezone.utc)
    trace_id = "1" * 32
    spans: list[SanitizedTraceSpan] = []
    counter = 0

    def add(
        stage: TraceStage,
        *,
        parent: str | None,
        start: float,
        end: float,
        outcome: TraceSpanOutcome = TraceSpanOutcome.SUCCEEDED,
        document_type: str | None = None,
    ) -> str:
        nonlocal counter
        counter += 1
        span_id = f"{counter:016x}"
        spans.append(
            SanitizedTraceSpan(
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent,
                stage=stage,
                outcome=outcome,
                started_at=base + timedelta(seconds=start),
                ended_at=base + timedelta(seconds=end),
                duration_ms=int((end - start) * 1_000),
                document_type=document_type,
            )
        )
        return span_id

    root = add(TraceStage.FINANCIAL_REVIEW, parent=None, start=0, end=30)
    add(
        TraceStage.INCOME_REVIEW_INPUT_VALIDATION,
        parent=root,
        start=0.1,
        end=0.2,
        outcome=TraceSpanOutcome.ACCEPTED,
    )
    extract = add(TraceStage.EXTRACT_DOCUMENTS, parent=root, start=1, end=20)

    def document_branch(offset: float, document_type: str) -> None:
        add(TraceStage.RUNTIME_PREFLIGHT, parent=extract, start=offset, end=offset + 0.1)
        add(
            TraceStage.INPUT_VALIDATION,
            parent=extract,
            start=offset + 0.1,
            end=offset + 0.2,
            outcome=TraceSpanOutcome.ACCEPTED,
        )
        add(
            TraceStage.DOCUMENT_STORAGE,
            parent=extract,
            start=offset + 0.2,
            end=offset + 0.3,
            document_type="unknown",
        )
        add(TraceStage.TELEMETRY_POLICY, parent=extract, start=offset + 0.3, end=offset + 0.4)
        agent = add(
            TraceStage.AGENT_1_EXTRACTION,
            parent=extract,
            start=offset + 0.5,
            end=offset + 4,
            document_type=document_type,
        )
        add(
            TraceStage.CLASSIFICATION,
            parent=agent,
            start=offset + 0.6,
            end=offset + 1,
            document_type=document_type,
        )
        add(
            TraceStage.DETERMINISTIC_EXTRACTION,
            parent=agent,
            start=offset + 1,
            end=offset + 2,
            document_type=document_type,
        )
        add(
            TraceStage.SCHEMA_VALIDATION,
            parent=agent,
            start=offset + 2,
            end=offset + 2.5,
            document_type=document_type,
        )
        add(
            TraceStage.EVIDENCE_GUARD,
            parent=agent,
            start=offset + 2.5,
            end=offset + 3,
            document_type=document_type,
        )
        add(
            TraceStage.AGENT_1_FINALIZE,
            parent=agent,
            start=offset + 3,
            end=offset + 3.5,
            document_type=document_type,
        )
        add(
            TraceStage.FINAL_REVIEW_DECISION,
            parent=extract,
            start=offset + 4,
            end=offset + 4.2,
            document_type=document_type,
        )

    document_branch(2, "pay_stub")
    document_branch(9, "tax_form")
    add(TraceStage.CROSS_DOCUMENT_IDENTITY_GATE, parent=root, start=20, end=21)
    add(TraceStage.VERIFICATION_INPUT_ASSEMBLE, parent=root, start=21, end=22)
    add(TraceStage.AGENT_2_VERIFICATION, parent=root, start=22, end=24)
    add(TraceStage.CRITIC_INPUT_ASSEMBLE, parent=root, start=24, end=25)
    add(TraceStage.AGENT_3_CRITIC, parent=root, start=25, end=27)
    add(TraceStage.FINAL_GATE, parent=root, start=27, end=28)
    assert len(spans) == TASK2_EXPECTED_SPAN_COUNT
    return tuple(reversed(spans))


def _task2_agent2_failure_spans() -> tuple[SanitizedTraceSpan, ...]:
    """Derive the exact observed 29-span fail-closed Agent 2 topology."""

    agent2_cause = SanitizedTraceCause(
        origin_stage=TraceStage.AGENT_2_VERIFICATION,
        kind=TraceCauseKind.TECHNICAL_FAILURE,
        reason_code="invalid_model_decision",
    )
    final_gate_cause = SanitizedTraceCause(
        origin_stage=TraceStage.FINAL_GATE,
        kind=TraceCauseKind.VALIDATION_FAILURE,
        reason_code="verification_failed",
    )
    updated: list[SanitizedTraceSpan] = []
    for span in _task2_spans():
        if span.stage in {
            TraceStage.CRITIC_INPUT_ASSEMBLE,
            TraceStage.AGENT_3_CRITIC,
        }:
            continue
        values = span.model_dump(mode="python", warnings="none")
        if span.stage is TraceStage.AGENT_2_VERIFICATION:
            values.update(
                outcome=TraceSpanOutcome.FAILED,
                causes=(agent2_cause,),
            )
        elif span.stage is TraceStage.FINAL_GATE:
            values.update(
                outcome=TraceSpanOutcome.FAILED,
                causes=(final_gate_cause,),
            )
        elif span.stage is TraceStage.FINANCIAL_REVIEW:
            values.update(
                outcome=TraceSpanOutcome.HUMAN_REVIEW,
                causes=(agent2_cause, final_gate_cause),
            )
        updated.append(SanitizedTraceSpan.model_validate(values))
    assert len(updated) == TASK2_AGENT2_FAILURE_SPAN_COUNT
    return tuple(updated)


def _overdeep_task2_spans() -> tuple[SanitizedTraceSpan, ...]:
    """Build a connected five-level tree outside the approved cloud shape."""

    started = datetime(2026, 9, 5, 12, 0, tzinfo=timezone.utc)
    stages = (
        TraceStage.FINANCIAL_REVIEW,
        TraceStage.EXTRACT_DOCUMENTS,
        TraceStage.AGENT_1_EXTRACTION,
        TraceStage.SCHEMA_VALIDATION,
        TraceStage.FINAL_REVIEW_DECISION,
    )
    spans: list[SanitizedTraceSpan] = []
    parent_span_id: str | None = None
    for index, stage in enumerate(stages, start=1):
        span_id = f"{index + 10:016x}"
        spans.append(
            SanitizedTraceSpan(
                trace_id="a" * 32,
                span_id=span_id,
                parent_span_id=parent_span_id,
                stage=stage,
                outcome=(
                    TraceSpanOutcome.HUMAN_REVIEW
                    if index == 1
                    else TraceSpanOutcome.SUCCEEDED
                ),
                started_at=started + timedelta(seconds=index - 1),
                ended_at=started + timedelta(seconds=10 - index),
                duration_ms=(11 - 2 * index) * 1_000,
            )
        )
        parent_span_id = span_id
    return tuple(spans)


def _projection() -> Task2TraceProjection:
    return project_task2_trace(
        case_id=TASK2_CASE_ID,
        outcome=_successful_outcome(),
        spans=_task2_spans(),
    )


def _failure_projection() -> Task2TraceProjection:
    return project_task2_trace(
        case_id=TASK2_CASE_ID,
        outcome=_agent2_failure_outcome(),
        spans=_task2_agent2_failure_spans(),
    )


def _accepted_pre_upload_contracts(
    outcome: IncomeReviewOutcome,
    spans: tuple[SanitizedTraceSpan, ...],
) -> tuple[TraceAdmissionRecord, Task2PreUploadQualityResult]:
    """Compute the accepted admission and quality facts before transport."""

    admission = assess_task2_trace_admission(
        case_authorized=True,
        outcome=outcome,
        spans=spans,
    )
    assert admission.status == "accepted"
    assert admission.reason_code is None
    assert admission.export_disposition == "full_trace"
    quality = trace_module.evaluate_task2_trace_before_upload(
        outcome=outcome,
        spans=spans,
    )
    return admission, quality


def _nested_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value).union(
            *( _nested_keys(item) for item in value.values() )
        )
    if isinstance(value, (list, tuple)):
        return set().union(*( _nested_keys(item) for item in value ))
    return set()


def _as_readback_run(
    run: dict[str, object],
    *,
    trace_url: str | None = None,
    session_id: UUID = UUID(int=2),
) -> SimpleNamespace:
    api_run = json.loads(json.dumps(run, default=str))
    api_run.setdefault("parent_run_id", None)
    api_run["start_time"] = datetime.fromisoformat(api_run["start_time"])
    api_run["end_time"] = datetime.fromisoformat(api_run["end_time"])
    api_run["session_id"] = session_id
    usage = api_run.get("outputs", {}).get("usage_metadata")
    if usage is not None:
        api_run["prompt_tokens"] = usage["input_tokens"]
        api_run["completion_tokens"] = usage["output_tokens"]
        api_run["total_tokens"] = usage["total_tokens"]
    return SimpleNamespace(**api_run, url=trace_url)


def test_loader_resolves_only_the_fixed_local_candidate_case() -> None:
    evaluation_case = load_task2_case()

    assert "dataset_path" not in inspect.signature(load_task2_case).parameters
    assert evaluation_case.case_id == TASK2_CASE_ID
    assert len(evaluation_case.bundle.documents) == 2
    assert all(
        document.declared_synthetic is True
        for document in evaluation_case.bundle.documents
    )
    assert all(
        document.content_type == "text/plain"
        for document in evaluation_case.bundle.documents
    )
    observed_hashes = tuple(
        hashlib.sha256(document.content).hexdigest()
        for document in evaluation_case.bundle.documents
    )
    assert observed_hashes == (
        "5b817c92b707df760e6294b9eff5c061ad54637c0035be503119cce08fa6332f",
        "acd273ebb5e1eddcd45d5ea69ecd04bf7a2e9c1cc06ad8a6970ab6bc882ebf43",
    )
    assert evaluation_case.label_status == "candidate_not_golden"
    assert evaluation_case.trace_export_permit is not None
    assert "trace_export_permit" not in repr(evaluation_case)
    assert "trace_export_permit" not in evaluation_case.model_dump()
    assert "trace_export_permit" not in evaluation_case.model_dump_json()

    parser_only_case = _load_task2_case_from_path(
        dataset_path=DEFAULT_TASK2_CANDIDATE_PATH
    )
    with pytest.raises(Task2CaseLoadError) as captured:
        _ = parser_only_case.trace_export_permit
    assert captured.value.code == "case_not_allowed"

    constructed_case = Task2EvaluationCase(bundle=evaluation_case.bundle)
    with pytest.raises(Task2CaseLoadError) as captured:
        _ = constructed_case.trace_export_permit
    assert captured.value.code == "case_not_allowed"

    with pytest.raises(Task2CaseLoadError) as captured:
        _load_task2_case_from_path(
            "FDR-E2E-EDGE-001",
            dataset_path=Path("not-read.csv"),
        )
    assert captured.value.code == "case_not_allowed"


def test_loader_rejects_missing_and_duplicate_target_rows(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"
    missing.write_text(
        DEFAULT_TASK2_CANDIDATE_PATH.read_text(encoding="utf-8").replace(
            TASK2_CASE_ID,
            "FDR-E2E-HP-REMOVED",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(Task2CaseLoadError) as captured:
        _load_task2_case_from_path(dataset_path=missing)
    assert captured.value.code == "case_missing"

    duplicate = tmp_path / "duplicate.csv"
    with DEFAULT_TASK2_CANDIDATE_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as source:
        reader = csv.DictReader(source)
        target = next(row for row in reader if row["case_id"] == TASK2_CASE_ID)
        fieldnames = reader.fieldnames
    assert fieldnames is not None
    with duplicate.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows((target, target))
    with pytest.raises(Task2CaseLoadError) as captured:
        _load_task2_case_from_path(dataset_path=duplicate)
    assert captured.value.code == "case_duplicate"


def test_loader_rejects_tampered_content_and_malformed_multiline_csv(
    tmp_path: Path,
) -> None:
    with DEFAULT_TASK2_CANDIDATE_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as source:
        reader = csv.DictReader(source, strict=True)
        target = next(row for row in reader if row["case_id"] == TASK2_CASE_ID)
        fieldnames = reader.fieldnames
    assert fieldnames is not None

    tampered = tmp_path / "tampered.csv"
    target["document_1_text"] += "X"
    with tampered.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(target)
    with pytest.raises(Task2CaseLoadError) as captured:
        _load_task2_case_from_path(dataset_path=tampered)
    assert captured.value.code == "case_invalid"

    malformed = tmp_path / "malformed.csv"
    malformed.write_text(
        f"{','.join(fieldnames)}\n\"{TASK2_CASE_ID}",
        encoding="utf-8",
    )
    with pytest.raises(Task2CaseLoadError) as captured:
        _load_task2_case_from_path(dataset_path=malformed)
    assert captured.value.code == "case_invalid"


def test_projection_is_parent_first_exact_and_privacy_allowlisted() -> None:
    projection = _projection()
    payloads = projection.sdk_runs()

    assert len(payloads) == TASK2_EXPECTED_SPAN_COUNT
    assert payloads[0]["id"] == projection.root_run_id
    assert projection.trace_id != UUID(hex="1" * 32)
    root_input = payloads[0]["inputs"]
    assert set(root_input) == {"case_id", "evaluation_attempt_id"}
    assert root_input["case_id"] == TASK2_CASE_ID
    assert isinstance(root_input["evaluation_attempt_id"], UUID)
    assert root_input["evaluation_attempt_id"].version == 4
    assert all(payload["inputs"] == {} for payload in payloads[1:])
    seen: set[UUID] = set()
    for payload in payloads:
        expected_keys = {
            "id",
            "trace_id",
            "dotted_order",
            "name",
            "run_type",
            "inputs",
            "outputs",
            "start_time",
            "end_time",
            "session_name",
        }
        if payload["id"] != projection.root_run_id:
            expected_keys.add("parent_run_id")
        assert set(payload) == expected_keys
        parent = payload.get("parent_run_id")
        assert parent is None or parent in seen
        seen.add(payload["id"])

    rendered = json.dumps(payloads, default=str)
    outbound_keys = _nested_keys(payloads)
    root_output = payloads[0]["outputs"]
    assert set(root_output) == {
        "operation_kind",
        "outcome",
        "causes",
        "review",
        "evaluation",
    }
    assert root_output["review"]["trace_span_count"] == TASK2_EXPECTED_SPAN_COUNT
    assert root_output["evaluation"] == {
        "result_schema_version": "1",
        "evaluator_version": "task2-pre-upload-v1",
        "evaluated_before_upload": True,
        "outcome_match": 1,
        "policy_route_match": 1,
        "trajectory_match": 0,
        "resource_bounds_pass": 1,
        "trace_completeness_pass": 0,
        "quality_pass": False,
    }
    identity_runs = [
        payload
        for payload in payloads
        if payload["name"] == TraceStage.CROSS_DOCUMENT_IDENTITY_GATE.value
    ]
    assert len(identity_runs) == 1
    assert identity_runs[0]["parent_run_id"] == projection.root_run_id
    assert identity_runs[0]["outputs"] == {
        "operation_kind": TraceOperationKind.GATE.value,
        "outcome": TraceSpanOutcome.SUCCEEDED.value,
        "causes": (),
    }
    candidate = load_task2_case()
    if any(
        document.content.decode("utf-8") in rendered
        for document in candidate.bundle.documents
    ):
        pytest.fail("local candidate document content entered the projection")
    for forbidden in (
        "document_1_text",
        "document_2_text",
        "employee_name",
        "employer_name",
        "ein",
        "amount",
        "prompt",
        "raw_model_output",
        "golden_rationale",
        "reviewed_by",
        "metadata",
        "extra",
        "tags",
        "events",
        "attachments",
    ):
        assert forbidden not in outbound_keys
    assert PRIVACY_SENTINEL not in rendered


def test_agent2_failure_projection_is_exact_complete_and_privacy_allowlisted(
) -> None:
    projection = _failure_projection()
    payloads = projection.sdk_runs()

    assert len(payloads) == TASK2_AGENT2_FAILURE_SPAN_COUNT
    root = payloads[0]
    review = root["outputs"]["review"]
    assert root["outputs"]["outcome"] == "human_review"
    assert review["status"] == "human_review"
    assert review["release_allowed"] is False
    assert review["final_reason_code"] == "processing_failure"
    assert review["failure_code"] == "verification_failed"
    assert review["verification_status"] == "failed"
    assert review["verification_failure_code"] == "invalid_model_decision"
    assert review["tool_call_count"] == 1
    assert review["invalid_decision_count"] == 2
    assert review["critic_attempt_count"] == 0
    assert review["critic_repair_count"] == 0
    assert review["trace_span_count"] == TASK2_AGENT2_FAILURE_SPAN_COUNT
    assert root["outputs"]["evaluation"] == {
        "result_schema_version": "1",
        "evaluator_version": "task2-pre-upload-v1",
        "evaluated_before_upload": True,
        "outcome_match": 0,
        "policy_route_match": 0,
        "trajectory_match": 0,
        "resource_bounds_pass": 1,
        "trace_completeness_pass": 0,
        "quality_pass": False,
    }

    stages = {payload["name"] for payload in payloads}
    assert TraceStage.CRITIC_INPUT_ASSEMBLE.value not in stages
    assert TraceStage.AGENT_3_CRITIC.value not in stages
    identity_runs = [
        payload
        for payload in payloads
        if payload["name"] == TraceStage.CROSS_DOCUMENT_IDENTITY_GATE.value
    ]
    assert len(identity_runs) == 1
    assert identity_runs[0]["parent_run_id"] == projection.root_run_id
    assert identity_runs[0]["outputs"] == {
        "operation_kind": TraceOperationKind.GATE.value,
        "outcome": TraceSpanOutcome.SUCCEEDED.value,
        "causes": (),
    }
    causes_by_stage = {
        payload["name"]: payload["outputs"]["causes"]
        for payload in payloads
        if payload["outputs"]["causes"]
    }
    assert set(causes_by_stage) == {
        TraceStage.FINANCIAL_REVIEW.value,
        TraceStage.AGENT_2_VERIFICATION.value,
        TraceStage.FINAL_GATE.value,
    }

    rendered = json.dumps(payloads, default=str)
    outbound_keys = _nested_keys(payloads)
    candidate = load_task2_case()
    if any(
        document.content.decode("utf-8") in rendered
        for document in candidate.bundle.documents
    ):
        pytest.fail("local candidate document content entered the failure projection")
    for forbidden in (
        "document_1_text",
        "document_2_text",
        "employee_name",
        "employer_name",
        "ein",
        "amount",
        "prompt",
        "raw_model_output",
        "metadata",
        "extra",
        "tags",
        "events",
        "attachments",
        "error",
    ):
        assert forbidden not in outbound_keys
    assert PRIVACY_SENTINEL not in rendered


def test_projection_rejects_crossed_or_mutated_trace_profiles() -> None:
    with pytest.raises(Task2TraceError) as captured:
        project_task2_trace(
            case_id=TASK2_CASE_ID,
            outcome=_successful_outcome(),
            spans=_task2_agent2_failure_spans(),
        )
    assert captured.value.code == "trace_invalid"

    with pytest.raises(Task2TraceError) as captured:
        project_task2_trace(
            case_id=TASK2_CASE_ID,
            outcome=_agent2_failure_outcome(),
            spans=_task2_spans(),
        )
    assert captured.value.code == "trace_invalid"

    failure_spans = list(_task2_agent2_failure_spans())
    agent2_index = next(
        index
        for index, span in enumerate(failure_spans)
        if span.stage is TraceStage.AGENT_2_VERIFICATION
    )
    values = failure_spans[agent2_index].model_dump(
        mode="python", warnings="none"
    )
    values["causes"] = ()
    failure_spans[agent2_index] = SanitizedTraceSpan.model_validate(values)
    with pytest.raises(Task2TraceError) as captured:
        project_task2_trace(
            case_id=TASK2_CASE_ID,
            outcome=_agent2_failure_outcome(),
            spans=tuple(failure_spans),
        )
    assert captured.value.code == "trace_invalid"


def test_projection_rejects_incomplete_or_constructed_spans() -> None:
    spans = _task2_spans()
    with pytest.raises(Task2TraceError) as captured:
        project_task2_trace(
            case_id=TASK2_CASE_ID,
            outcome=_successful_outcome(),
            spans=spans[:-1],
        )
    assert captured.value.code == "trace_invalid"

    malformed = SanitizedTraceSpan.model_construct(
        **{
            **spans[0].model_dump(mode="python"),
            "trace_id": PRIVACY_SENTINEL,
        }
    )
    with pytest.raises(Task2TraceError) as captured:
        project_task2_trace(
            case_id=TASK2_CASE_ID,
            outcome=_successful_outcome(),
            spans=(malformed, *spans[1:]),
        )
    assert captured.value.code == "trace_invalid"
    assert PRIVACY_SENTINEL not in str(captured.value)


def test_upload_uses_one_safe_batch_and_verifies_every_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    captured_kwargs: dict[str, object] = {}
    captured_runs: list[dict[str, object]] = []

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            calls.append("construct")
            captured_kwargs.update(kwargs)

        def batch_ingest_runs(self, *, create: list[dict[str, object]]) -> None:
            calls.append("batch_ingest_runs")
            captured_runs.extend(create)

        def list_runs(self, **kwargs: object):
            calls.append("list_runs")
            assert kwargs["limit"] == TASK2_EXPECTED_SPAN_COUNT + 1
            observed = []
            for run in captured_runs:
                observed.append(
                    _as_readback_run(
                        run,
                        trace_url=(
                            "https://smith.langchain.com/o/test/r/trace"
                            if "parent_run_id" not in run
                            else None
                        ),
                    )
                )
            return iter(observed)

        def close(self, *, timeout: int) -> None:
            calls.append("close")
            assert timeout == 0

    monkeypatch.setattr(trace_module, "_Task2LangSmithClient", FakeClient)
    evaluation_case = load_task2_case()
    outcome = _successful_outcome()
    spans = _task2_spans()
    admission, quality = _accepted_pre_upload_contracts(outcome, spans)
    receipt = trace_module._upload_task2_trace(
        settings=LangSmithEvalSettings(api_key=TEST_API_KEY),
        case_permit=evaluation_case.trace_export_permit,
        outcome=outcome,
        spans=spans,
        admission=admission,
        quality=quality,
    )

    assert calls == ["construct", "batch_ingest_runs", "list_runs", "close"]
    assert len(captured_runs) == TASK2_EXPECTED_SPAN_COUNT
    assert receipt.trace_id == captured_runs[0]["trace_id"]
    assert receipt.root_run_id == captured_runs[0]["id"]
    assert receipt.verified_run_count == TASK2_EXPECTED_SPAN_COUNT
    assert receipt.trace_url == "https://smith.langchain.com/o/test/r/trace"
    assert captured_kwargs["auto_batch_tracing"] is False
    assert captured_kwargs["omit_traced_runtime_info"] is True
    assert captured_kwargs["hide_metadata"] is True
    assert captured_kwargs["info"] == {}
    assert captured_kwargs["tracing_sampling_rate"] == 1.0
    assert captured_kwargs["session"].trust_env is False
    assert callable(captured_kwargs["hide_inputs"])
    assert callable(captured_kwargs["hide_outputs"])


def test_agent2_failure_uploads_and_reads_back_all_29_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_runs: list[dict[str, object]] = []
    observed_limits: list[int] = []

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            pass

        def batch_ingest_runs(self, *, create: list[dict[str, object]]) -> None:
            captured_runs.extend(create)

        def list_runs(self, **kwargs: object):
            observed_limits.append(kwargs["limit"])
            return iter(
                _as_readback_run(
                    run,
                    trace_url=(
                        "https://smith.langchain.com/o/test/r/failure-trace"
                        if "parent_run_id" not in run
                        else None
                    ),
                )
                for run in captured_runs
            )

        def close(self, *, timeout: int) -> None:
            assert timeout == 0

    monkeypatch.setattr(trace_module, "_Task2LangSmithClient", FakeClient)
    evaluation_case = load_task2_case()
    outcome = _agent2_failure_outcome()
    spans = _task2_agent2_failure_spans()
    admission, quality = _accepted_pre_upload_contracts(outcome, spans)
    receipt = trace_module._upload_task2_trace(
        settings=LangSmithEvalSettings(api_key=TEST_API_KEY),
        case_permit=evaluation_case.trace_export_permit,
        outcome=outcome,
        spans=spans,
        admission=admission,
        quality=quality,
    )

    assert len(captured_runs) == TASK2_AGENT2_FAILURE_SPAN_COUNT
    assert observed_limits == [TASK2_AGENT2_FAILURE_SPAN_COUNT + 1]
    assert receipt.span_count == TASK2_AGENT2_FAILURE_SPAN_COUNT
    assert receipt.verified_run_count == TASK2_AGENT2_FAILURE_SPAN_COUNT
    assert receipt.trace_url == "https://smith.langchain.com/o/test/r/failure-trace"


def test_upload_api_requires_a_canonical_case_capability() -> None:
    signature = inspect.signature(trace_module._upload_task2_trace)

    assert "upload_task2_trace" not in trace_module.__all__
    assert "projection" not in signature.parameters
    assert "case_id" not in signature.parameters
    assert "declared_synthetic" not in signature.parameters
    assert {
        "case_permit",
        "outcome",
        "spans",
        "admission",
        "quality",
    }.issubset(signature.parameters)


def test_forged_case_capability_is_rejected_before_client_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client_calls = 0

    def forbidden_client(**kwargs: object) -> object:
        nonlocal client_calls
        client_calls += 1
        return object()

    monkeypatch.setattr(trace_module, "_Task2LangSmithClient", forbidden_client)
    outcome = _successful_outcome()
    spans = _task2_spans()
    admission, quality = _accepted_pre_upload_contracts(outcome, spans)
    for forged_permit in (object(), None):
        with pytest.raises(Task2TraceError) as captured:
            trace_module._upload_task2_trace(
                settings=LangSmithEvalSettings(api_key=TEST_API_KEY),
                case_permit=forged_permit,
                outcome=outcome,
                spans=spans,
                admission=admission,
                quality=quality,
            )
        assert captured.value.code == "case_not_allowed"
    assert client_calls == 0


def test_safe_admission_marker_uses_one_allowlisted_run_and_readback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    captured_runs: list[dict[str, object]] = []
    captured_kwargs: dict[str, object] = {}

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            calls.append("construct")
            captured_kwargs.update(kwargs)

        def batch_ingest_runs(self, *, create: list[dict[str, object]]) -> None:
            calls.append("batch_ingest_runs")
            captured_runs.extend(create)

        def list_runs(self, **kwargs: object):
            calls.append("list_runs")
            assert kwargs["limit"] == 2
            return iter(
                _as_readback_run(
                    captured_runs[0],
                    trace_url="https://smith.langchain.com/o/test/r/admission-marker",
                )
                for _ in range(1)
            )

        def close(self, *, timeout: int) -> None:
            calls.append("close")
            assert timeout == 0

    monkeypatch.setattr(trace_module, "_Task2LangSmithClient", FakeClient)
    admission = TraceAdmissionRecord(
        status="rejected",
        reason_code="hierarchy_invalid",
        export_disposition="safe_marker",
    )
    receipt = trace_module._upload_task2_admission_marker(
        settings=LangSmithEvalSettings(api_key=TEST_API_KEY),
        case_permit=load_task2_case().trace_export_permit,
        admission=admission,
    )

    assert calls == ["construct", "batch_ingest_runs", "list_runs", "close"]
    assert len(captured_runs) == 1
    marker = captured_runs[0]
    assert marker["name"] == "evaluation.trace_admission"
    assert marker["run_type"] == "chain"
    assert marker["inputs"] == {"evaluation_attempt_id": admission.attempt_id}
    assert marker["outputs"] == {
        "record_schema_version": "1",
        "status": "rejected",
        "reason_code": "hierarchy_invalid",
    }
    assert not {
        "case_id",
        "outcome",
        "spans",
        "document_text",
        "employee_name",
        "employer_name",
        "ein",
        "amount",
        "prompt",
        "raw_model_output",
    }.intersection(_nested_keys(marker))
    assert captured_kwargs["hide_metadata"] is True
    assert callable(captured_kwargs["hide_inputs"])
    assert callable(captured_kwargs["hide_outputs"])
    assert receipt.admission_attempt_id == admission.attempt_id
    assert receipt.verified_run_count == 1
    assert receipt.trace_url == (
        "https://smith.langchain.com/o/test/r/admission-marker"
    )


def test_unauthorized_admission_cannot_create_a_cloud_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client_calls = 0

    def forbidden_client(**kwargs: object) -> object:
        nonlocal client_calls
        client_calls += 1
        return object()

    monkeypatch.setattr(trace_module, "_Task2LangSmithClient", forbidden_client)
    admission = TraceAdmissionRecord(
        status="rejected",
        reason_code="case_not_authorized",
        export_disposition="local_only",
    )

    with pytest.raises(Task2TraceError) as captured:
        trace_module._upload_task2_admission_marker(
            settings=LangSmithEvalSettings(api_key=TEST_API_KEY),
            case_permit=load_task2_case().trace_export_permit,
            admission=admission,
        )

    assert captured.value.code == "trace_invalid"
    assert client_calls == 0


def test_readback_poll_is_bounded_for_eventual_consistency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_runs: list[dict[str, object]] = []
    list_calls = 0
    delays: list[float] = []

    class EventuallyConsistentClient:
        def __init__(self, **kwargs: object) -> None:
            pass

        def batch_ingest_runs(self, *, create: list[dict[str, object]]) -> None:
            captured_runs.extend(create)

        def list_runs(self, **kwargs: object):
            nonlocal list_calls
            list_calls += 1
            visible = captured_runs[:5] if list_calls == 1 else captured_runs
            return iter(_as_readback_run(run) for run in visible)

        def close(self, *, timeout: int) -> None:
            pass

    monkeypatch.setattr(
        trace_module,
        "_Task2LangSmithClient",
        EventuallyConsistentClient,
    )
    monkeypatch.setattr(trace_module, "sleep", delays.append)

    evaluation_case = load_task2_case()
    outcome = _successful_outcome()
    spans = _task2_spans()
    admission, quality = _accepted_pre_upload_contracts(outcome, spans)
    receipt = trace_module._upload_task2_trace(
        settings=LangSmithEvalSettings(api_key=TEST_API_KEY),
        case_permit=evaluation_case.trace_export_permit,
        outcome=outcome,
        spans=spans,
        admission=admission,
        quality=quality,
    )

    assert receipt.verified_run_count == TASK2_EXPECTED_SPAN_COUNT
    assert list_calls == 2
    assert delays == [0.5]


def test_task2_transport_pins_origin_paths_and_disables_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_kwargs: dict[str, object] = {}

    def capture_request(
        _session: Session,
        method: str,
        url: str,
        **kwargs: object,
    ) -> object:
        request_kwargs.update(kwargs)
        return object()

    monkeypatch.setattr(Session, "request", capture_request)
    session = trace_module._Task2PinnedSession()
    session.request(
        "POST",
        "https://api.smith.langchain.com/runs/batch",
        data=b"{}",
    )
    assert request_kwargs["allow_redirects"] is False
    with pytest.raises(RuntimeError) as captured:
        session.request(
            "POST",
            "https://unapproved.invalid/runs/batch",
            data=b"{}",
        )
    assert str(captured.value) == "task2_transport_rejected_request"

    send_kwargs: dict[str, object] = {}

    def capture_send(
        _session: Session,
        request: object,
        **kwargs: object,
    ) -> object:
        send_kwargs.update(kwargs)
        return object()

    monkeypatch.setattr(Session, "send", capture_send)
    prepared = Request(
        "POST",
        "https://api.smith.langchain.com/runs/query",
        data=b"{}",
    ).prepare()
    session.send(
        prepared,
        allow_redirects=False,
        stream=False,
        verify=True,
        cert=None,
        proxies={},
        timeout=(5.0, 15.0),
    )
    assert send_kwargs["allow_redirects"] is False


def test_task2_client_caps_sdk_application_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_attempts: list[int] = []

    def capture_request(
        _client: RealLangSmithClient,
        method: str,
        pathname: str,
        **kwargs: object,
    ) -> object:
        observed_attempts.append(kwargs["stop_after_attempt"])
        return object()

    monkeypatch.setattr(
        RealLangSmithClient,
        "request_with_retries",
        capture_request,
    )
    client = trace_module._Task2LangSmithClient(
        api_url="https://api.smith.langchain.com",
        api_key=TEST_API_KEY,
        session=trace_module._Task2PinnedSession(),
        auto_batch_tracing=False,
        info={},
    )
    try:
        client.request_with_retries(
            "POST",
            "/runs/batch",
            stop_after_attempt=3,
        )
    finally:
        client.close(timeout=0)
    assert observed_attempts == [1]


def test_real_sdk_serializer_keeps_the_final_batch_allowlisted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inspect LangSmith's final JSON body without opening a network connection."""

    captured_bodies: list[dict[str, object]] = []

    def capture_batch(
        _client: RealLangSmithClient,
        body: bytes,
        **kwargs: object,
    ) -> None:
        captured_bodies.append(json.loads(body))

    monkeypatch.setattr(
        RealLangSmithClient,
        "_post_batch_ingest_runs",
        capture_batch,
    )
    session = Session()
    session.trust_env = False
    client = RealLangSmithClient(
        api_url="https://api.smith.langchain.com",
        api_key=TEST_API_KEY,
        session=session,
        auto_batch_tracing=False,
        hide_inputs=trace_module._allow_task2_inputs,
        hide_outputs=trace_module._allow_task2_outputs,
        hide_metadata=True,
        omit_traced_runtime_info=True,
        info={},
        tracing_sampling_rate=1.0,
        max_batch_size_bytes=8_000_000,
    )
    try:
        client.batch_ingest_runs(create=_projection().sdk_runs())
        client.batch_ingest_runs(create=_failure_projection().sdk_runs())
    finally:
        client.close(timeout=0)

    assert len(captured_bodies) == 2
    assert [len(body["post"]) for body in captured_bodies] == [
        TASK2_EXPECTED_SPAN_COUNT,
        TASK2_AGENT2_FAILURE_SPAN_COUNT,
    ]
    for body in captured_bodies:
        assert body.get("patch", []) == []
        runs = body["post"]
        root_input = runs[0]["inputs"]
        assert set(root_input) == {"case_id", "evaluation_attempt_id"}
        assert root_input["case_id"] == TASK2_CASE_ID
        assert UUID(root_input["evaluation_attempt_id"]).version == 4
        assert set(runs[0]["outputs"]) == {
            "operation_kind",
            "outcome",
            "causes",
            "review",
            "evaluation",
        }
        assert runs[0]["outputs"]["evaluation"]["evaluated_before_upload"] is True
        assert all(run["inputs"] == {} for run in runs[1:])
    outbound_keys = _nested_keys(captured_bodies)
    assert not {
        "extra",
        "metadata",
        "tags",
        "events",
        "attachments",
        "serialized",
        "error",
        "document_1_text",
        "document_2_text",
        "employee_name",
        "employer_name",
        "ein",
        "amount",
        "prompt",
        "raw_model_output",
    }.intersection(outbound_keys)
    rendered = json.dumps(captured_bodies)
    candidate = load_task2_case()
    private_values = [
        *(document.filename for document in candidate.bundle.documents),
        "SYNTHETIC PERSON ALPHA",
        "SYNTHETIC LABS LLC",
        "000-00-0001",
        "00-0000001",
        "$6,250.00",
        "$75,000.00",
    ]
    if any(value in rendered for value in private_values):
        pytest.fail("a private candidate value entered the SDK wire body")


def test_upload_failure_is_closed_and_never_attempts_readback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[str] = []

    class FailingClient:
        def __init__(self, **kwargs: object) -> None:
            self.callback = kwargs["tracing_error_callback"]

        def batch_ingest_runs(self, *, create: list[dict[str, object]]) -> None:
            calls.append("batch_ingest_runs")
            print(PRIVACY_SENTINEL)
            self.callback(RuntimeError(PRIVACY_SENTINEL))

        def list_runs(self, **kwargs: object):
            calls.append("list_runs")
            return iter(())

        def close(self, *, timeout: int) -> None:
            calls.append("close")

    monkeypatch.setattr(trace_module, "_Task2LangSmithClient", FailingClient)
    evaluation_case = load_task2_case()
    outcome = _successful_outcome()
    spans = _task2_spans()
    admission, quality = _accepted_pre_upload_contracts(outcome, spans)
    with pytest.raises(Task2TraceError) as captured:
        trace_module._upload_task2_trace(
            settings=LangSmithEvalSettings(api_key=TEST_API_KEY),
            case_permit=evaluation_case.trace_export_permit,
            outcome=outcome,
            spans=spans,
            admission=admission,
            quality=quality,
        )

    assert captured.value.code == "upload_failed"
    assert PRIVACY_SENTINEL not in str(captured.value)
    assert calls == ["batch_ingest_runs", "close"]
    output = capsys.readouterr()
    assert PRIVACY_SENTINEL not in output.out
    assert PRIVACY_SENTINEL not in output.err


def test_invalid_source_trace_is_rejected_before_client_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client_calls = 0

    def forbidden_client(**kwargs: object) -> object:
        nonlocal client_calls
        client_calls += 1
        return object()

    monkeypatch.setattr(trace_module, "_Task2LangSmithClient", forbidden_client)
    evaluation_case = load_task2_case()
    outcome = _successful_outcome()
    spans = _task2_spans()
    admission, quality = _accepted_pre_upload_contracts(outcome, spans)
    with pytest.raises(Task2TraceError) as captured:
        trace_module._upload_task2_trace(
            settings=LangSmithEvalSettings(api_key=TEST_API_KEY),
            case_permit=evaluation_case.trace_export_permit,
            outcome=outcome,
            spans=spans[:-1],
            admission=admission,
            quality=quality,
        )

    assert captured.value.code == "trace_invalid"
    assert client_calls == 0


def test_canonical_case_runs_through_the_real_local_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep only model decisions mocked; exercise real agents, gates, and spans."""

    _install_happy_decisions(monkeypatch)
    _install_compatible_critic_decisions(monkeypatch)
    sink = BufferedSanitizedTraceSink()
    context_before = get_tracing_context()
    orchestrator = runner_module.IncomeReviewOrchestrator.local(
        tmp_path / "canonical_task2_review",
        trace_sink=sink,
    )

    outcome = orchestrator.review(load_task2_case().bundle)
    projection = project_task2_trace(
        case_id=TASK2_CASE_ID,
        outcome=outcome,
        spans=sink.spans,
    )

    assert outcome.status is WorkflowStatus.RELEASED
    assert outcome.tool_call_count == 3
    assert outcome.critic_attempt_count == 1
    assert len(sink.spans) == TASK3_EXPECTED_SPAN_COUNT
    assert len(projection.runs) == TASK3_EXPECTED_SPAN_COUNT
    assert get_tracing_context() == context_before


def test_deep_projection_types_paths_and_privacy_are_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_happy_decisions(monkeypatch)
    _install_compatible_critic_decisions(monkeypatch)
    sink = BufferedSanitizedTraceSink()
    orchestrator = runner_module.IncomeReviewOrchestrator.local(
        tmp_path / "deep_projection",
        trace_sink=sink,
    )

    outcome = orchestrator.review(load_task2_case().bundle)
    projection = project_task2_trace(
        case_id=TASK2_CASE_ID,
        outcome=outcome,
        spans=sink.spans,
    )
    runs = projection.sdk_runs()

    assert len(runs) == TASK3_EXPECTED_SPAN_COUNT
    observed_operation_kinds: set[TraceOperationKind] = set()
    for run in runs:
        stage = TraceStage(run["name"])
        expected_operation_kind = operation_kind_for_stage(stage)
        observed_operation_kinds.add(expected_operation_kind)
        assert run["outputs"]["operation_kind"] == expected_operation_kind.value
        assert run["run_type"] == (
            "llm"
            if expected_operation_kind is TraceOperationKind.MODEL
            else "tool"
            if expected_operation_kind is TraceOperationKind.TOOL
            else "chain"
        )
    assert observed_operation_kinds == set(TraceOperationKind)
    model_stages = {
        TraceStage.AGENT_2_MODEL_CALL.value,
        TraceStage.AGENT_3_MODEL_INITIAL.value,
        TraceStage.AGENT_3_MODEL_REPAIR.value,
    }
    assert all(
        run["run_type"] == ("llm" if run["name"] in model_stages else "tool")
        for run in runs
        if run["name"] in model_stages | {TraceStage.AGENT_2_TOOL_CALL.value}
    )
    assert all(
        run["run_type"] == "chain"
        for run in runs
        if run["name"] not in model_stages | {TraceStage.AGENT_2_TOOL_CALL.value}
    )
    by_id = {run["id"]: run for run in runs}
    for run in runs:
        if run["name"] == TraceStage.AGENT_2_MODEL_CALL.value:
            assert by_id[run["parent_run_id"]]["name"] == (
                TraceStage.AGENT_2_MODEL_DECISION.value
            )
        if run["name"] == TraceStage.AGENT_2_TOOL_CALL.value:
            assert by_id[run["parent_run_id"]]["name"] == (
                TraceStage.AGENT_2_EXECUTE_TOOL.value
            )
    rendered = json.dumps(runs, default=str)
    keys = _nested_keys(runs)
    assert not {
        "prompt",
        "response",
        "raw_model_output",
        "context",
        "model",
        "provider",
        "cost",
        "amount",
        "evidence_ref",
        "normalized_ref",
        "provenance",
        "metadata",
        "tags",
        "events",
        "attachments",
    }.intersection(keys)
    assert PRIVACY_SENTINEL not in rendered


def test_safe_root_summary_keeps_all_closed_failure_lineage() -> None:
    """Root-only LangSmith queries retain every safe terminal failure code."""

    outcome = IncomeReviewOutcome(
        status=WorkflowStatus.HUMAN_REVIEW,
        release_allowed=False,
        final_reason_code=IncomeReviewReasonCode.PROCESSING_FAILURE,
        failure_code=IncomeReviewFailureCode.INTERNAL_FAILURE,
        upstream_failure_codes=(FailureCode.INTERNAL_FAILURE,),
        handoff_failure_code=VerificationHandoffFailureCode.INVALID_INPUT,
        verification_failure_code=VerificationFailureCode.INVALID_MODEL_DECISION,
        critic_handoff_failure_code=CriticHandoffFailureCode.INVALID_INPUT,
        critic_failure_code=CriticFailureCode.MODEL_DECISION_FAILED,
    )

    summary = trace_module._safe_summary(outcome, trace_span_count=1)
    rendered = summary.model_dump(mode="json", exclude_none=True, warnings="none")

    assert rendered["upstream_failure_codes"] == ["internal_failure"]
    assert rendered["handoff_failure_code"] == "invalid_input"
    assert rendered["verification_failure_code"] == "invalid_model_decision"
    assert rendered["critic_handoff_failure_code"] == "invalid_input"
    assert rendered["critic_failure_code"] == "model_decision_failed"
    assert PRIVACY_SENTINEL not in json.dumps(rendered)


def test_current_agent2_failure_deep_path_is_complete_without_critic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts: list[VerificationDecisionContext] = []

    def decide(
        _adapter: ProviderToolDecisionModel,
        context: VerificationDecisionContext,
    ) -> VerificationToolDecision:
        contexts.append(context)
        if len(contexts) == 1:
            pay_stub = next(
                evidence
                for evidence in context.evidence
                if evidence.document_type is DocumentType.PAY_STUB
            )
            return VerificationToolDecision(
                action=DecisionAction.CALL_TOOL,
                tool_name=VerificationToolName.NORMALIZE_PAYSTUB_INCOME,
                evidence_ref=pay_stub.evidence_ref,
            )
        return VerificationToolDecision(action=DecisionAction.COMPLETE)

    monkeypatch.setattr(ProviderToolDecisionModel, "decide", decide)
    critic_contexts = _install_compatible_critic_decisions(monkeypatch)
    sink = BufferedSanitizedTraceSink()
    orchestrator = runner_module.IncomeReviewOrchestrator.local(
        tmp_path / "deep_agent2_failure",
        trace_sink=sink,
    )

    outcome = orchestrator.review(load_task2_case().bundle)
    projection = project_task2_trace(
        case_id=TASK2_CASE_ID,
        outcome=outcome,
        spans=sink.spans,
    )

    assert len(contexts) == 3
    assert critic_contexts == []
    assert outcome.status is WorkflowStatus.HUMAN_REVIEW
    assert outcome.tool_call_count == 1
    assert outcome.invalid_decision_count == 2
    assert len(sink.spans) == TASK3_AGENT2_FAILURE_SPAN_COUNT
    assert len(projection.runs) == TASK3_AGENT2_FAILURE_SPAN_COUNT
    stages = [run.name for run in projection.runs]
    assert TraceStage.AGENT_3_CRITIC.value not in stages
    assert TraceStage.AGENT_3_MODEL_INITIAL.value not in stages
    assert stages.count(TraceStage.AGENT_2_MODEL_CALL.value) == 3
    assert stages.count(TraceStage.AGENT_2_TOOL_CALL.value) == 1


def test_agent2_single_repair_has_one_retry_attempt_and_bounded_55_spans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts: list[VerificationDecisionContext] = []

    def decide(
        _adapter: ProviderToolDecisionModel,
        context: VerificationDecisionContext,
    ) -> VerificationToolDecision:
        contexts.append(context)
        if len(contexts) == 1:
            raise InvalidToolDecisionError(
                InvalidToolDecisionReason.SCHEMA_VIOLATION
            )
        return _next_happy_decision(context)

    monkeypatch.setattr(ProviderToolDecisionModel, "decide", decide)
    _install_compatible_critic_decisions(monkeypatch)
    sink = BufferedSanitizedTraceSink()
    orchestrator = runner_module.IncomeReviewOrchestrator.local(
        tmp_path / "deep_agent2_repair",
        trace_sink=sink,
    )

    outcome = orchestrator.review(load_task2_case().bundle)
    projection = project_task2_trace(
        case_id=TASK2_CASE_ID,
        outcome=outcome,
        spans=sink.spans,
    )

    assert outcome.status is WorkflowStatus.RELEASED
    assert outcome.invalid_decision_count == 1
    assert outcome.tool_call_count == 3
    assert len(contexts) == 5
    assert len(projection.runs) == 55
    retry_runs = [
        run
        for run in projection.runs
        if run.outputs.details is not None
        and run.outputs.details.retry_number == 1
    ]
    assert {run.name for run in retry_runs} == {
        TraceStage.AGENT_2_MODEL_DECISION.value,
        TraceStage.AGENT_2_MODEL_CALL.value,
        TraceStage.AGENT_2_DECISION_GUARD.value,
    }
    assert {run.outputs.details.attempt_number for run in retry_runs} == {2}


def test_rejected_tool_recovery_projects_four_tool_runs_and_57_total(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts: list[VerificationDecisionContext] = []

    def decide(
        _adapter: ProviderToolDecisionModel,
        context: VerificationDecisionContext,
    ) -> VerificationToolDecision:
        contexts.append(context)
        if len(contexts) == 1:
            pay_stub = next(
                evidence
                for evidence in context.evidence
                if evidence.document_type is DocumentType.PAY_STUB
            )
            return VerificationToolDecision(
                action=DecisionAction.CALL_TOOL,
                tool_name=VerificationToolName.NORMALIZE_W2_INCOME,
                evidence_ref=pay_stub.evidence_ref,
            )
        return _next_happy_decision(context)

    monkeypatch.setattr(ProviderToolDecisionModel, "decide", decide)
    _install_compatible_critic_decisions(monkeypatch)
    sink = BufferedSanitizedTraceSink()
    orchestrator = runner_module.IncomeReviewOrchestrator.local(
        tmp_path / "deep_tool_repair",
        trace_sink=sink,
    )

    outcome = orchestrator.review(load_task2_case().bundle)
    projection = project_task2_trace(
        case_id=TASK2_CASE_ID,
        outcome=outcome,
        spans=sink.spans,
    )

    assert outcome.status is WorkflowStatus.RELEASED
    assert outcome.tool_call_count == 4
    assert outcome.invalid_decision_count == 1
    assert len(contexts) == 5
    assert len(projection.runs) == 57
    tool_runs = [
        run
        for run in projection.runs
        if run.name == TraceStage.AGENT_2_TOOL_CALL.value
    ]
    assert len(tool_runs) == 4
    assert [run.run_type for run in tool_runs] == ["tool"] * 4
    assert tool_runs[0].outputs.outcome == TraceSpanOutcome.REJECTED.value
    assert tool_runs[0].outputs.causes[0].reason_code == "invalid_tool_arguments"


def test_critic_repair_adds_only_the_bounded_second_llm_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_happy_decisions(monkeypatch)
    contexts: list[CriticDecisionContext] = []

    def decide(
        _adapter: ProviderCriticDecisionModel,
        context: CriticDecisionContext,
    ) -> CriticDecision:
        contexts.append(context)
        if len(contexts) == 1:
            raise InvalidCriticDecisionError(
                InvalidCriticDecisionReason.SCHEMA_VIOLATION
            )
        return CriticDecision(
            outcome=CriticDisposition.GROUNDED,
            reason_code=CriticReasonCode.EVIDENCE_CONSISTENT,
        )

    monkeypatch.setattr(ProviderCriticDecisionModel, "decide", decide)
    sink = BufferedSanitizedTraceSink()
    orchestrator = runner_module.IncomeReviewOrchestrator.local(
        tmp_path / "deep_critic_repair",
        trace_sink=sink,
    )

    outcome = orchestrator.review(load_task2_case().bundle)
    projection = project_task2_trace(
        case_id=TASK2_CASE_ID,
        outcome=outcome,
        spans=sink.spans,
    )

    assert outcome.status is WorkflowStatus.RELEASED
    assert outcome.critic_attempt_count == 2
    assert outcome.critic_repair_count == 1
    assert len(projection.runs) == TASK3_CRITIC_REPAIR_SPAN_COUNT
    critic_runs = [
        run
        for run in projection.runs
        if run.name
        in {
            TraceStage.AGENT_3_MODEL_INITIAL.value,
            TraceStage.AGENT_3_MODEL_REPAIR.value,
        }
    ]
    assert [run.name for run in critic_runs] == [
        TraceStage.AGENT_3_MODEL_INITIAL.value,
        TraceStage.AGENT_3_MODEL_REPAIR.value,
    ]
    assert [run.run_type for run in critic_runs] == ["llm", "llm"]
    assert [run.outputs.outcome for run in critic_runs] == [
        TraceSpanOutcome.REJECTED.value,
        TraceSpanOutcome.SUCCEEDED.value,
    ]


def test_deep_projection_rejects_partial_or_misparented_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_happy_decisions(monkeypatch)
    _install_compatible_critic_decisions(monkeypatch)
    sink = BufferedSanitizedTraceSink()
    orchestrator = runner_module.IncomeReviewOrchestrator.local(
        tmp_path / "deep_mutations",
        trace_sink=sink,
    )
    outcome = orchestrator.review(load_task2_case().bundle)
    spans = list(sink.spans)
    projection = project_task2_trace(
        case_id=TASK2_CASE_ID,
        outcome=outcome,
        spans=tuple(spans),
    )

    guard_index = next(
        index
        for index, span in enumerate(spans)
        if span.stage is TraceStage.AGENT_2_DECISION_GUARD
    )
    with pytest.raises(Task2TraceError) as captured:
        project_task2_trace(
            case_id=TASK2_CASE_ID,
            outcome=outcome,
            spans=tuple(spans[:guard_index] + spans[guard_index + 1 :]),
        )
    assert captured.value.code == "trace_invalid"

    model_index = next(
        index
        for index, span in enumerate(spans)
        if span.stage is TraceStage.AGENT_2_MODEL_CALL
    )
    outer = next(
        span for span in spans if span.stage is TraceStage.AGENT_2_VERIFICATION
    )
    values = spans[model_index].model_dump(mode="python", warnings="none")
    values["parent_span_id"] = outer.span_id
    spans[model_index] = SanitizedTraceSpan.model_validate(values)
    with pytest.raises(Task2TraceError) as captured:
        project_task2_trace(
            case_id=TASK2_CASE_ID,
            outcome=outcome,
            spans=tuple(spans),
        )
    assert captured.value.code == "trace_invalid"

    projected_values = projection.model_dump(mode="python", warnings="none")
    model_run = next(
        run
        for run in projected_values["runs"]
        if run["name"] == TraceStage.AGENT_2_MODEL_CALL.value
    )
    model_run["run_type"] = "chain"
    with pytest.raises(ValueError):
        Task2TraceProjection.model_validate(projected_values)

    projected_values = projection.model_dump(mode="python", warnings="none")
    projected_values["runs"][0]["outputs"]["usage_metadata"] = {
        "input_tokens": 1,
        "output_tokens": 1,
        "total_tokens": 2,
    }
    with pytest.raises(ValueError):
        Task2TraceProjection.model_validate(projected_values)


def test_llm_usage_is_native_paired_and_verified_on_readback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_happy_decisions(monkeypatch)
    _install_compatible_critic_decisions(monkeypatch)
    sink = BufferedSanitizedTraceSink()
    orchestrator = runner_module.IncomeReviewOrchestrator.local(
        tmp_path / "deep_usage",
        trace_sink=sink,
    )
    outcome = orchestrator.review(load_task2_case().bundle)
    spans = list(sink.spans)
    model_indexes = [
        index
        for index, span in enumerate(spans)
        if span.stage is TraceStage.AGENT_2_MODEL_CALL
    ][:2]
    for model_index, token_pair in zip(model_indexes, ((41, 7), (13, 5))):
        values = spans[model_index].model_dump(mode="python", warnings="none")
        source_details = spans[model_index].details
        assert source_details is not None
        detail_values = source_details.model_dump(
            mode="python",
            exclude_none=True,
            warnings="none",
        )
        detail_values.update(
            input_token_count=token_pair[0],
            output_token_count=token_pair[1],
        )
        values["details"] = SanitizedTraceDetails(**detail_values)
        spans[model_index] = SanitizedTraceSpan.model_validate(values)

    projection = project_task2_trace(
        case_id=TASK2_CASE_ID,
        outcome=outcome,
        spans=tuple(spans),
    )
    payloads = projection.sdk_runs()
    usage_runs = [
        run
        for run in payloads
        if run["outputs"].get("usage_metadata") is not None
    ]
    assert len(usage_runs) == 2
    assert all(run["run_type"] == "llm" for run in usage_runs)
    assert usage_runs[0]["outputs"]["usage_metadata"] == {
        "input_tokens": 41,
        "output_tokens": 7,
        "total_tokens": 48,
    }
    assert usage_runs[1]["outputs"]["usage_metadata"] == {
        "input_tokens": 13,
        "output_tokens": 5,
        "total_tokens": 18,
    }
    assert not {
        "input_token_count",
        "output_token_count",
        "cost",
    }.intersection(_nested_keys(payloads))

    observed = [_as_readback_run(run) for run in payloads]
    observed_by_id = {str(run.id): run for run in observed}
    payload_by_id = {str(run["id"]): run for run in payloads}
    server_rollups = {run_id: [0, 0] for run_id in payload_by_id}
    for usage_payload in usage_runs:
        usage = usage_payload["outputs"]["usage_metadata"]
        rollup_id: str | None = str(usage_payload["id"])
        while rollup_id is not None:
            server_rollups[rollup_id][0] += usage["input_tokens"]
            server_rollups[rollup_id][1] += usage["output_tokens"]
            parent_id = payload_by_id[rollup_id].get("parent_run_id")
            rollup_id = str(parent_id) if parent_id is not None else None
    for run_id, (input_tokens, output_tokens) in server_rollups.items():
        observed_run = observed_by_id[run_id]
        observed_run.prompt_tokens = input_tokens
        observed_run.completion_tokens = output_tokens
        observed_run.total_tokens = input_tokens + output_tokens
    assert trace_module._verify_readback(projection, observed) is None
    usage_observed = next(
        run for run in observed if getattr(run, "prompt_tokens", None) == 41
    )
    usage_observed.prompt_tokens = 42
    with pytest.raises(Task2TraceError) as captured:
        trace_module._verify_readback(projection, observed)
    assert captured.value.code == "verification_failed"
    usage_observed.prompt_tokens = 41
    root_observed = next(run for run in observed if run.parent_run_id is None)
    assert (
        root_observed.prompt_tokens,
        root_observed.completion_tokens,
        root_observed.total_tokens,
    ) == (54, 12, 66)
    root_observed.prompt_tokens = 1
    with pytest.raises(Task2TraceError) as captured:
        trace_module._verify_readback(projection, observed)
    assert captured.value.code == "verification_failed"


@pytest.fixture
def runner_admission_audit_path(tmp_path: Path) -> Path:
    """Keep every runner admission record outside the repository's ``.local``."""

    return tmp_path / "trace-admission" / "events.jsonl"


def _install_runner_review(
    monkeypatch: pytest.MonkeyPatch,
    *,
    outcome: IncomeReviewOutcome,
    spans: tuple[SanitizedTraceSpan, ...],
    events: list[str] | None = None,
) -> None:
    """Install one local review double that emits the supplied safe trace."""

    class FakeOrchestrator:
        def __init__(self, sink: BufferedSanitizedTraceSink) -> None:
            self.sink = sink

        def review(self, bundle: object) -> IncomeReviewOutcome:
            if events is not None:
                events.append("local_review")
            assert len(bundle.documents) == 2
            for span in spans:
                self.sink.emit_span(span)
            return outcome

    def local_factory(
        root: Path,
        *,
        settings: object,
        trace_sink: BufferedSanitizedTraceSink,
        storage: object,
    ) -> FakeOrchestrator:
        assert root.name.startswith("financial-reviewer-task2-")
        assert storage == LocalStorageSettings()
        return FakeOrchestrator(trace_sink)

    monkeypatch.setattr(
        runner_module,
        "IncomeReviewOrchestrator",
        SimpleNamespace(local=local_factory),
    )


def _assert_single_private_admission_record(audit_path: Path) -> None:
    """Prove a runner test appended one closed event to its private JSONL."""

    records = audit_path.read_text(encoding="utf-8").splitlines()
    assert len(records) == 1
    payload = json.loads(records[0])
    assert payload["sequence"] == 1
    assert payload["metadata"]["component"] == "telemetry"
    assert payload["metadata"]["action"] == "trace_admission_assessed"
    assert PRIVACY_SENTINEL not in records[0]


def test_public_runner_causally_loads_reviews_and_exports_the_canonical_case(
    monkeypatch: pytest.MonkeyPatch,
    runner_admission_audit_path: Path,
) -> None:
    """Exercise review, durable admission, upload, and readback without network I/O."""

    _install_happy_decisions(monkeypatch)
    _install_compatible_critic_decisions(monkeypatch)
    captured_runs: list[dict[str, object]] = []

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            pass

        def batch_ingest_runs(self, *, create: list[dict[str, object]]) -> None:
            captured_runs.extend(create)

        def list_runs(self, **kwargs: object):
            return iter(
                _as_readback_run(
                    run,
                    trace_url=(
                        "https://smith.langchain.com/o/test/r/causal-trace"
                        if "parent_run_id" not in run
                        else None
                    ),
                )
                for run in captured_runs
            )

        def close(self, *, timeout: int) -> None:
            assert timeout == 0

    monkeypatch.setattr(trace_module, "_Task2LangSmithClient", FakeClient)

    result = run_task2_one_case(
        {"LANGSMITH_API_KEY": TEST_API_KEY},
        admission_audit_path=runner_admission_audit_path,
    )

    assert result.status == "uploaded"
    assert result.local_review_status == WorkflowStatus.RELEASED.value
    assert result.release_allowed is True
    assert result.tool_call_count == 3
    assert result.critic_attempt_count == 1
    assert result.span_count == TASK3_EXPECTED_SPAN_COUNT
    assert result.verified_run_count == TASK3_EXPECTED_SPAN_COUNT
    assert len(captured_runs) == TASK3_EXPECTED_SPAN_COUNT
    assert result.admission is not None
    assert result.admission.status == "accepted"
    assert result.admission_audit_sequence == 1
    assert result.quality is not None
    assert result.quality.evaluated_before_upload is True
    assert result.quality.quality_pass is True
    root_inputs = captured_runs[0]["inputs"]
    assert root_inputs["case_id"] == TASK2_CASE_ID
    assert root_inputs["evaluation_attempt_id"] == result.admission.attempt_id
    assert result.trace_url == "https://smith.langchain.com/o/test/r/causal-trace"
    _assert_single_private_admission_record(runner_admission_audit_path)


def test_runner_orders_review_admission_quality_then_full_upload(
    monkeypatch: pytest.MonkeyPatch,
    runner_admission_audit_path: Path,
) -> None:
    """The cloud boundary opens only after local review, audit, and evaluation."""

    events: list[str] = []
    spans = _task2_spans()
    outcome = _successful_outcome()
    _install_runner_review(
        monkeypatch,
        outcome=outcome,
        spans=spans,
        events=events,
    )
    persist = runner_module._persist_trace_admission
    evaluate = runner_module.evaluate_task2_trace_before_upload

    def ordered_persist(
        admission: TraceAdmissionRecord,
        *,
        audit_path: Path,
    ) -> int:
        assert events == ["local_review"]
        sequence = persist(admission, audit_path=audit_path)
        events.append("durable_admission_append")
        return sequence

    def ordered_evaluate(**kwargs: object) -> Task2PreUploadQualityResult:
        assert events == ["local_review", "durable_admission_append"]
        events.append("pre_upload_quality")
        return evaluate(**kwargs)

    def ordered_upload(**kwargs: object) -> Task2TraceReceipt:
        assert events == [
            "local_review",
            "durable_admission_append",
            "pre_upload_quality",
        ]
        events.append("langsmith_upload")
        assert set(kwargs) == {
            "settings",
            "case_permit",
            "outcome",
            "spans",
            "admission",
            "quality",
        }
        assert trace_module._is_task2_export_permit(kwargs["case_permit"])
        admission = kwargs["admission"]
        quality = kwargs["quality"]
        assert isinstance(admission, TraceAdmissionRecord)
        assert isinstance(quality, Task2PreUploadQualityResult)
        projection = trace_module.project_task2_observed_trace(
            case_id=TASK2_CASE_ID,
            outcome=kwargs["outcome"],
            spans=kwargs["spans"],
            admission=admission,
            quality=quality,
        )
        root_inputs = projection.sdk_runs()[0]["inputs"]
        assert root_inputs["evaluation_attempt_id"] == admission.attempt_id
        return Task2TraceReceipt(
            trace_id=projection.trace_id,
            root_run_id=projection.root_run_id,
            span_count=len(spans),
            verified_run_count=len(spans),
        )

    monkeypatch.setattr(runner_module, "_persist_trace_admission", ordered_persist)
    monkeypatch.setattr(
        runner_module,
        "evaluate_task2_trace_before_upload",
        ordered_evaluate,
    )
    monkeypatch.setattr(runner_module, "_upload_task2_trace", ordered_upload)

    result = run_task2_one_case(
        {"LANGSMITH_API_KEY": TEST_API_KEY},
        admission_audit_path=runner_admission_audit_path,
    )

    assert events == [
        "local_review",
        "durable_admission_append",
        "pre_upload_quality",
        "langsmith_upload",
    ]
    assert result.status == "uploaded"
    assert result.exit_code == 0
    assert result.local_review_status == WorkflowStatus.RELEASED.value
    assert result.span_count == len(spans)
    assert result.verified_run_count == len(spans)
    assert result.admission_audit_sequence == 1
    assert result.admission is not None
    assert result.quality is not None
    _assert_single_private_admission_record(runner_admission_audit_path)


def test_runner_preserves_released_outcome_when_langsmith_upload_fails(
    monkeypatch: pytest.MonkeyPatch,
    runner_admission_audit_path: Path,
) -> None:
    spans = _task2_spans()
    outcome = _successful_outcome()
    _install_runner_review(monkeypatch, outcome=outcome, spans=spans)
    upload_kwargs: dict[str, object] = {}

    def fail_upload(**kwargs: object) -> Task2TraceReceipt:
        upload_kwargs.update(kwargs)
        raise Task2TraceError("upload_failed")

    monkeypatch.setattr(runner_module, "_upload_task2_trace", fail_upload)

    result = run_task2_one_case(
        {"LANGSMITH_API_KEY": TEST_API_KEY},
        admission_audit_path=runner_admission_audit_path,
    )

    assert result.status == "upload_failed"
    assert result.exit_code == 4
    assert result.local_review_status == WorkflowStatus.RELEASED.value
    assert result.release_allowed is True
    assert result.final_reason_code == "consistent_income_grounded"
    assert result.span_count == len(spans)
    assert result.admission is not None
    assert result.admission.status == "accepted"
    assert result.admission_audit_sequence == 1
    assert result.quality is not None
    assert upload_kwargs["admission"] == result.admission
    assert upload_kwargs["quality"] == result.quality
    _assert_single_private_admission_record(runner_admission_audit_path)


def test_agent2_failure_decision_is_preserved_and_uploaded(
    monkeypatch: pytest.MonkeyPatch,
    runner_admission_audit_path: Path,
) -> None:
    outcome = _agent2_failure_outcome()
    spans = _task2_agent2_failure_spans()
    upload_calls: list[Task2TraceProjection] = []
    _install_runner_review(monkeypatch, outcome=outcome, spans=spans)

    def fake_upload(**kwargs: object) -> Task2TraceReceipt:
        admission = kwargs["admission"]
        quality = kwargs["quality"]
        assert isinstance(admission, TraceAdmissionRecord)
        assert isinstance(quality, Task2PreUploadQualityResult)
        projection = trace_module.project_task2_observed_trace(
            case_id=TASK2_CASE_ID,
            outcome=kwargs["outcome"],
            spans=kwargs["spans"],
            admission=admission,
            quality=quality,
        )
        upload_calls.append(projection)
        assert projection.sdk_runs()[0]["inputs"]["evaluation_attempt_id"] == (
            admission.attempt_id
        )
        return Task2TraceReceipt(
            trace_id=projection.trace_id,
            root_run_id=projection.root_run_id,
            span_count=len(spans),
            verified_run_count=len(spans),
        )

    monkeypatch.setattr(runner_module, "_upload_task2_trace", fake_upload)

    result = run_task2_one_case(
        {"LANGSMITH_API_KEY": TEST_API_KEY},
        admission_audit_path=runner_admission_audit_path,
    )

    assert len(upload_calls) == 1
    assert len(upload_calls[0].runs) == len(spans)
    assert result.status == "uploaded"
    assert result.exit_code == 0
    assert result.local_review_status == WorkflowStatus.HUMAN_REVIEW.value
    assert result.release_allowed is False
    assert result.failure_code == IncomeReviewFailureCode.VERIFICATION_FAILED.value
    assert result.verification_failure_code == "invalid_model_decision"
    assert result.span_count == len(spans)
    assert result.verified_run_count == len(spans)
    assert result.trace_id is not None
    assert result.admission is not None
    assert result.admission.status == "accepted"
    assert result.quality is not None
    assert result.quality.quality_pass is False
    _assert_single_private_admission_record(runner_admission_audit_path)


def test_unexpected_structurally_valid_two_span_trace_is_scored_and_uploaded(
    monkeypatch: pytest.MonkeyPatch,
    runner_admission_audit_path: Path,
) -> None:
    """Quality failure is useful evidence and cannot suppress an admitted trace."""

    outcome = IncomeReviewOutcome(
        status=WorkflowStatus.HUMAN_REVIEW,
        release_allowed=False,
        final_reason_code=IncomeReviewReasonCode.PROCESSING_FAILURE,
        failure_code=IncomeReviewFailureCode.INTERNAL_FAILURE,
    )
    source = _task2_spans()
    root = next(span for span in source if span.parent_span_id is None)
    validation = next(
        span
        for span in source
        if span.stage is TraceStage.INCOME_REVIEW_INPUT_VALIDATION
    )
    spans = (validation, root)
    uploaded: list[Task2TraceProjection] = []
    _install_runner_review(monkeypatch, outcome=outcome, spans=spans)

    def fake_upload(**kwargs: object) -> Task2TraceReceipt:
        admission = kwargs["admission"]
        quality = kwargs["quality"]
        assert isinstance(admission, TraceAdmissionRecord)
        assert isinstance(quality, Task2PreUploadQualityResult)
        assert admission.export_disposition == "full_trace"
        assert quality.quality_pass is False
        projection = trace_module.project_task2_observed_trace(
            case_id=TASK2_CASE_ID,
            outcome=kwargs["outcome"],
            spans=kwargs["spans"],
            admission=admission,
            quality=quality,
        )
        uploaded.append(projection)
        root_inputs = projection.sdk_runs()[0]["inputs"]
        assert root_inputs["evaluation_attempt_id"] == admission.attempt_id
        return Task2TraceReceipt(
            trace_id=projection.trace_id,
            root_run_id=projection.root_run_id,
            span_count=2,
            verified_run_count=2,
        )

    monkeypatch.setattr(runner_module, "_upload_task2_trace", fake_upload)

    result = run_task2_one_case(
        {"LANGSMITH_API_KEY": TEST_API_KEY},
        admission_audit_path=runner_admission_audit_path,
    )

    assert len(uploaded) == 1
    assert len(uploaded[0].runs) == 2
    assert result.status == "uploaded"
    assert result.exit_code == 0
    assert result.local_review_status == WorkflowStatus.HUMAN_REVIEW.value
    assert result.release_allowed is False
    assert result.span_count == 2
    assert result.verified_run_count == 2
    assert result.admission is not None
    assert result.admission.status == "accepted"
    assert result.admission.export_disposition == "full_trace"
    assert result.quality is not None
    assert result.quality.quality_pass is False
    _assert_single_private_admission_record(runner_admission_audit_path)


def test_overdeep_trace_is_rejected_before_quality_or_full_upload(
    monkeypatch: pytest.MonkeyPatch,
    runner_admission_audit_path: Path,
) -> None:
    """Admission and projection share one depth ceiling at the cloud boundary."""

    outcome = IncomeReviewOutcome(
        status=WorkflowStatus.HUMAN_REVIEW,
        release_allowed=False,
        final_reason_code=IncomeReviewReasonCode.PROCESSING_FAILURE,
        failure_code=IncomeReviewFailureCode.INTERNAL_FAILURE,
    )
    spans = _overdeep_task2_spans()
    marker_calls: list[TraceAdmissionRecord] = []
    _install_runner_review(monkeypatch, outcome=outcome, spans=spans)

    def safe_marker(**kwargs: object) -> trace_module.Task2AdmissionMarkerReceipt:
        admission = kwargs["admission"]
        assert isinstance(admission, TraceAdmissionRecord)
        assert admission.reason_code == "hierarchy_invalid"
        marker_calls.append(admission)
        return trace_module.Task2AdmissionMarkerReceipt(
            admission_attempt_id=admission.attempt_id,
            trace_id=UUID(int=3),
            reason_code="hierarchy_invalid",
        )

    monkeypatch.setattr(runner_module, "_upload_task2_admission_marker", safe_marker)
    monkeypatch.setattr(
        runner_module,
        "evaluate_task2_trace_before_upload",
        lambda **kwargs: pytest.fail("rejected trace cannot reach quality scoring"),
    )
    monkeypatch.setattr(
        runner_module,
        "_upload_task2_trace",
        lambda **kwargs: pytest.fail("rejected trace cannot reach full upload"),
    )

    result = run_task2_one_case(
        {"LANGSMITH_API_KEY": TEST_API_KEY},
        admission_audit_path=runner_admission_audit_path,
    )

    assert len(marker_calls) == 1
    assert result.status == "trace_invalid"
    assert result.admission is not None
    assert result.admission.status == "rejected"
    assert result.admission.reason_code == "hierarchy_invalid"
    assert result.admission.export_disposition == "safe_marker"
    assert result.admission_audit_sequence == 1
    assert result.quality is None
    assert result.admission_marker_trace_id == UUID(int=3)
    _assert_single_private_admission_record(runner_admission_audit_path)


def test_zero_span_hierarchy_rejection_uploads_exactly_one_safe_marker(
    monkeypatch: pytest.MonkeyPatch,
    runner_admission_audit_path: Path,
) -> None:
    """An authorized unsafe hierarchy exports a fresh marker, not source fields."""

    outcome = IncomeReviewOutcome(
        status=WorkflowStatus.HUMAN_REVIEW,
        release_allowed=False,
        final_reason_code=IncomeReviewReasonCode.PROCESSING_FAILURE,
        failure_code=IncomeReviewFailureCode.INTERNAL_FAILURE,
    )
    _install_runner_review(monkeypatch, outcome=outcome, spans=())
    marker_calls: list[TraceAdmissionRecord] = []
    marker_payloads: list[dict[str, object]] = []

    def fake_marker(**kwargs: object) -> trace_module.Task2AdmissionMarkerReceipt:
        assert set(kwargs) == {"settings", "case_permit", "admission"}
        assert trace_module._is_task2_export_permit(kwargs["case_permit"])
        admission = kwargs["admission"]
        assert isinstance(admission, TraceAdmissionRecord)
        marker_calls.append(admission)
        safe_payload = admission.model_dump(mode="json", warnings="none")
        assert set(safe_payload) == {
            "record_schema_version",
            "attempt_id",
            "occurred_at",
            "status",
            "reason_code",
            "export_disposition",
        }
        assert not {
            "case_id",
            "outcome",
            "spans",
            "document_text",
            "prompt",
            "raw_model_output",
            "employee_name",
            "employer_name",
            "ein",
            "amount",
        }.intersection(_nested_keys(safe_payload))
        marker_payload = trace_module._admission_marker_run(admission).sdk_run()
        marker_payloads.append(marker_payload)
        assert marker_payload["inputs"] == {
            "evaluation_attempt_id": admission.attempt_id
        }
        assert marker_payload["outputs"] == {
            "record_schema_version": "1",
            "status": "rejected",
            "reason_code": "hierarchy_invalid",
        }
        assert "parent_run_id" not in marker_payload
        assert not {
            "case_id",
            "outcome",
            "spans",
            "document_text",
            "prompt",
            "raw_model_output",
            "employee_name",
            "employer_name",
            "ein",
            "amount",
        }.intersection(_nested_keys(marker_payload))
        marker_trace_id = marker_payload["trace_id"]
        assert isinstance(marker_trace_id, UUID)
        return trace_module.Task2AdmissionMarkerReceipt(
            admission_attempt_id=admission.attempt_id,
            trace_id=marker_trace_id,
            reason_code="hierarchy_invalid",
        )

    monkeypatch.setattr(runner_module, "_upload_task2_admission_marker", fake_marker)
    monkeypatch.setattr(
        runner_module,
        "_upload_task2_trace",
        lambda **kwargs: pytest.fail("rejected source trace must not be uploaded"),
    )

    result = run_task2_one_case(
        {"LANGSMITH_API_KEY": TEST_API_KEY},
        admission_audit_path=runner_admission_audit_path,
    )

    assert len(marker_calls) == 1
    assert len(marker_payloads) == 1
    assert result.status == "trace_invalid"
    assert result.exit_code == 3
    assert result.local_review_status == WorkflowStatus.HUMAN_REVIEW.value
    assert result.span_count == 0
    assert result.trace_id is None
    assert result.admission is not None
    assert result.admission.status == "rejected"
    assert result.admission.reason_code == "hierarchy_invalid"
    assert result.admission.export_disposition == "safe_marker"
    assert result.admission_audit_sequence == 1
    assert result.quality is None
    assert result.admission_marker_trace_id == marker_payloads[0]["trace_id"]
    assert result.admission_marker_verified_run_count == 1
    _assert_single_private_admission_record(runner_admission_audit_path)


def test_admission_audit_append_failure_prevents_quality_and_every_upload(
    monkeypatch: pytest.MonkeyPatch,
    runner_admission_audit_path: Path,
) -> None:
    """Durable local evidence is mandatory before evaluation or cloud action."""

    spans = _task2_spans()
    outcome = _successful_outcome()
    _install_runner_review(monkeypatch, outcome=outcome, spans=spans)

    def fail_audit(*args: object, **kwargs: object) -> int:
        raise RuntimeError(PRIVACY_SENTINEL)

    monkeypatch.setattr(runner_module, "_persist_trace_admission", fail_audit)
    monkeypatch.setattr(
        runner_module,
        "evaluate_task2_trace_before_upload",
        lambda **kwargs: pytest.fail("quality evaluation must follow durable audit"),
    )
    monkeypatch.setattr(
        runner_module,
        "_upload_task2_trace",
        lambda **kwargs: pytest.fail("full upload must follow durable audit"),
    )
    monkeypatch.setattr(
        runner_module,
        "_upload_task2_admission_marker",
        lambda **kwargs: pytest.fail("marker upload must follow durable audit"),
    )
    monkeypatch.setattr(
        trace_module,
        "_Task2LangSmithClient",
        lambda **kwargs: pytest.fail("network client must not be created"),
    )

    result = run_task2_one_case(
        {"LANGSMITH_API_KEY": TEST_API_KEY},
        admission_audit_path=runner_admission_audit_path,
    )

    assert result.status == "admission_audit_failed"
    assert result.exit_code == 4
    assert result.local_review_status == WorkflowStatus.RELEASED.value
    assert result.release_allowed is True
    assert result.span_count == len(spans)
    assert result.admission is not None
    assert result.admission.status == "accepted"
    assert result.admission_audit_sequence == 0
    assert result.quality is None
    assert not runner_admission_audit_path.exists()


@pytest.mark.parametrize(
    "case_failure_status",
    ("case_not_allowed", "case_missing", "case_duplicate", "case_invalid"),
)
def test_unloadable_case_admission_is_audited_and_remains_local_only(
    monkeypatch: pytest.MonkeyPatch,
    runner_admission_audit_path: Path,
    case_failure_status: str,
) -> None:
    """No case capability means no review, quality evaluation, marker, or client."""

    monkeypatch.setattr(
        runner_module,
        "load_task2_case",
        lambda: (_ for _ in ()).throw(Task2CaseLoadError(case_failure_status)),
    )
    monkeypatch.setattr(
        runner_module,
        "IncomeReviewOrchestrator",
        SimpleNamespace(local=lambda *args, **kwargs: pytest.fail("no local review")),
    )
    monkeypatch.setattr(
        runner_module,
        "evaluate_task2_trace_before_upload",
        lambda **kwargs: pytest.fail("unauthorized case cannot be evaluated"),
    )
    monkeypatch.setattr(
        runner_module,
        "_upload_task2_trace",
        lambda **kwargs: pytest.fail("unauthorized case cannot upload a trace"),
    )
    monkeypatch.setattr(
        runner_module,
        "_upload_task2_admission_marker",
        lambda **kwargs: pytest.fail("unauthorized case cannot upload a marker"),
    )
    monkeypatch.setattr(
        trace_module,
        "_Task2LangSmithClient",
        lambda **kwargs: pytest.fail("unauthorized case cannot create a client"),
    )

    result = run_task2_one_case(
        {"LANGSMITH_API_KEY": TEST_API_KEY},
        admission_audit_path=runner_admission_audit_path,
    )

    assert result.status == case_failure_status
    assert result.exit_code == 2
    assert result.local_review_status is None
    assert result.span_count == 0
    assert result.admission is not None
    assert result.admission.status == "rejected"
    assert result.admission.reason_code == "case_not_authorized"
    assert result.admission.export_disposition == "local_only"
    assert result.admission_audit_sequence == 1
    assert result.quality is None
    assert result.admission_marker_trace_id is None
    assert result.admission_marker_verified_run_count == 0
    _assert_single_private_admission_record(runner_admission_audit_path)


def test_command_boundary_normalizes_unexpected_private_exceptions(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unexpected_failure() -> object:
        print(PRIVACY_SENTINEL)
        raise RuntimeError(PRIVACY_SENTINEL)

    monkeypatch.setattr(runner_module, "run_task2_one_case", unexpected_failure)

    exit_code = runner_module.main()

    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert exit_code == 3
    assert result["status"] == "review_failed"
    assert PRIVACY_SENTINEL not in captured.out
    assert PRIVACY_SENTINEL not in captured.err
