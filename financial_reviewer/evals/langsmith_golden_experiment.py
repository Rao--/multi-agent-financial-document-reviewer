"""Publish the post-identity-gate 40-case run as a new LangSmith experiment.

This is a deliberately separate lineage from the Task 5 calibration experiment.
It accepts only the already-executed, locally evaluated ``Task6GoldenRunResult``
and opens a constrained LangSmith boundary only after all 40 admitted traces have
been revalidated.  Synthetic document material, prompts, raw model output, and
local correlation identifiers are never part of the wire projection.
"""

from __future__ import annotations

import io
import json
import logging
import re
import warnings
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from time import sleep
from typing import Final, Literal, TypeAlias, cast
from urllib.parse import urlsplit
from uuid import UUID, uuid5

from langsmith import Client
from langsmith.utils import (
    LangSmithAuthError,
    LangSmithConnectionError,
    LangSmithError,
    LangSmithNotFoundError,
    LangSmithRateLimitError,
    LangSmithRequestTimeout,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from requests import PreparedRequest, Session
from urllib3.util import Retry

from financial_reviewer.evals.golden_dataset import (
    TASK6_GOLDEN_CASE_IDS,
    TASK6_GOLDEN_DATASET_NAME,
    TASK6_GOLDEN_DATASET_VERSION,
    TASK6_REVIEWED_CSV_SHA256,
    Task6GoldenCaseId,
    Task6GoldenExample,
    Task6GoldenManifest,
    load_task6_golden_manifest,
)
from financial_reviewer.evals.golden_evaluation import (
    TASK6_GOLDEN_EVALUATOR_VERSION,
    Task6GoldenEvaluationResult,
    Task6ObservedExecution,
)
from financial_reviewer.evals.golden_target import (
    Task6GoldenCaseRun,
    Task6GoldenRunResult,
)
from financial_reviewer.evals.langsmith_golden_dataset import (
    TASK6_GOLDEN_CANDIDATE_TAG,
)
from financial_reviewer.evals.langsmith_runtime import (
    LangSmithEvalConfigurationError,
    LangSmithEvalSettings,
    validate_langsmith_eval_settings,
)
from financial_reviewer.evals.langsmith_pilot_experiment import (
    TASK5_EXPERIMENT_NAME,
)
from financial_reviewer.foundation.config import (
    UnsafeRuntimeConfigurationError,
    ensure_cloud_tracing_disabled,
)
from financial_reviewer.local.telemetry import (
    SafeDocumentType,
    SafeTraceDecisionAction,
    SafeTraceToolName,
    SanitizedTraceCause,
    SanitizedTraceDetails,
    SanitizedTraceSpan,
    TraceOperationKind,
    TraceSpanOutcome,
    TraceStage,
    operation_kind_for_stage,
)


TASK9_EXPERIMENT_NAME: Final[str] = "week4-identity-gate-v1"
TASK9_EXPERIMENT_DESCRIPTION: Final[str] = (
    "Task 9 forty-case post-identity-gate deterministic experiment."
)
TASK9_EXPERIMENT_CONTRACT_VERSION: Final[str] = "task9-identity-gate-v1"
TASK9_IMPLEMENTATION_VERSION: Final[str] = "identity-gate-v1"
TASK9_BASELINE_EXPERIMENT_NAME: Final[str] = TASK5_EXPERIMENT_NAME
TASK9_EXPECTED_CASE_COUNT: Final[int] = 40
TASK9_EXPECTED_SPAN_COUNT: Final[int] = 1787
TASK9_RUN_FEEDBACK_KEYS: Final[tuple[str, ...]] = (
    "outcome_contract_match",
    "policy_route_match",
    "trajectory_match",
    "resource_bounds_pass",
    "trace_completeness_pass",
    "trace_privacy_pass",
)
TASK9_PROJECT_FEEDBACK_KEY: Final[str] = "false_release_count"

# These namespaces are intentionally unrelated to Task 5.  The experiment name
# is also part of each UUIDv5 seed, making cross-experiment collision impossible.
_RUN_NAMESPACE: Final[UUID] = UUID("183ee4aa-483d-4b10-9898-d680f6833b24")
_FEEDBACK_NAMESPACE: Final[UUID] = UUID(
    "44676a65-6206-4582-a720-ab6e260fab7d"
)
_CLIENT_TIMEOUT_MS: Final[tuple[int, int]] = (5_000, 15_000)
_MAX_BATCH_SIZE_BYTES: Final[int] = 8_000_000
_RUN_READBACK_INTERVAL_SECONDS: Final[float] = 1.1
_READBACK_DELAYS_SECONDS: Final[tuple[float, ...]] = (1.5, 10.5, 10.5, 10.5)
_LANGSMITH_DATASET_SPLIT_KEY: Final[str] = "dataset_split"
_LANGSMITH_DATASET_SPLIT_VALUE: Final[list[str]] = ["base"]
_UUID_PATH = re.compile(
    r"^/datasets/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
    r"[0-9a-f]{4}-[0-9a-f]{12}/version$"
)
_STATIC_ALLOWED_ROUTES: Final[dict[str, frozenset[str]]] = {
    "/datasets": frozenset({"GET"}),
    "/examples": frozenset({"GET"}),
    "/sessions": frozenset({"GET", "POST"}),
    "/runs/batch": frozenset({"POST"}),
    "/runs/query": frozenset({"POST"}),
    "/feedback": frozenset({"GET", "POST"}),
}

Task9GoldenExperimentFailureCode: TypeAlias = Literal[
    "configuration_invalid",
    "golden_invalid",
    "trace_not_exportable",
    "dataset_contract_mismatch",
    "experiment_contract_mismatch",
    "transport_rejected",
    "authentication_failed",
    "connection_timeout",
    "connection_failed",
    "rate_limited",
    "service_unavailable",
    "upload_failed",
    "feedback_failed",
    "verification_failed",
]


class Task9GoldenExperimentError(RuntimeError):
    """Fixed-code failure that never includes source or remote payload data."""

    def __init__(self, code: Task9GoldenExperimentFailureCode) -> None:
        self.code = code
        super().__init__(code)


class _Task9TransportRejected(RuntimeError):
    def __init__(self) -> None:
        super().__init__("task9_experiment_transport_rejected_request")


class _ClosedModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )


class GoldenExperimentSpec(_ClosedModel):
    """Immutable identity and acceptance contract for one experiment lineage."""

    experiment_name: str = Field(min_length=1, max_length=128)
    description: str = Field(min_length=1, max_length=500)
    contract_version: str = Field(min_length=1, max_length=100)
    implementation_version: str = Field(min_length=1, max_length=100)
    baseline_experiment_name: str = Field(min_length=1, max_length=128)
    expected_case_count: Literal[40] = 40
    expected_span_count: int = Field(strict=True, ge=40, le=2_280)
    run_namespace: UUID
    feedback_namespace: UUID
    require_clean_run: bool = False
    require_exact_wire_readback: bool = False

    @model_validator(mode="after")
    def require_distinct_namespaces(self) -> "GoldenExperimentSpec":
        if self.run_namespace == self.feedback_namespace:
            raise ValueError("run and feedback namespaces must differ")
        return self


_TASK9_SPEC = GoldenExperimentSpec(
    experiment_name=TASK9_EXPERIMENT_NAME,
    description=TASK9_EXPERIMENT_DESCRIPTION,
    contract_version=TASK9_EXPERIMENT_CONTRACT_VERSION,
    implementation_version=TASK9_IMPLEMENTATION_VERSION,
    baseline_experiment_name=TASK9_BASELINE_EXPERIMENT_NAME,
    expected_span_count=TASK9_EXPECTED_SPAN_COUNT,
    run_namespace=_RUN_NAMESPACE,
    feedback_namespace=_FEEDBACK_NAMESPACE,
)


class _RootInputs(_ClosedModel):
    case_id: Task6GoldenCaseId


class _ChildInputs(_ClosedModel):
    pass


class _SafeDetails(_ClosedModel):
    attempt_number: int | None = Field(default=None, ge=1, le=5)
    tool_call_number: int | None = Field(default=None, ge=1, le=4)
    decision_action: SafeTraceDecisionAction | None = None
    tool_name: SafeTraceToolName | None = None
    retry_number: Literal[1] | None = None

    @model_validator(mode="after")
    def require_content(self) -> "_SafeDetails":
        if not self.model_dump(exclude_none=True):
            raise ValueError("empty projected details")
        return self


class _SafeUsage(_ClosedModel):
    input_tokens: int = Field(ge=0, le=1_000_000)
    output_tokens: int = Field(ge=0, le=1_000_000)
    total_tokens: int = Field(ge=0, le=2_000_000)

    @model_validator(mode="after")
    def require_total(self) -> "_SafeUsage":
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("invalid token total")
        return self


class _SpanOutputs(_ClosedModel):
    outcome: TraceSpanOutcome
    operation_kind: TraceOperationKind
    document_type: SafeDocumentType | None = None
    causes: tuple[SanitizedTraceCause, ...] = ()
    details: _SafeDetails | None = None
    usage_metadata: _SafeUsage | None = None
    observed: Task6ObservedExecution | None = None
    evaluation: Task6GoldenEvaluationResult | None = None


def _wire_outputs(value: object) -> dict[str, object]:
    """Validate the closed output schema, then remove local correlation IDs."""

    raw = (
        value.model_dump(mode="json", exclude_none=True, warnings="none")
        if isinstance(value, BaseModel)
        else value
    )
    if type(raw) is dict:
        raw = dict(cast(dict[str, object], raw))
        for section_name in ("observed", "evaluation"):
            section = raw.get(section_name)
            if type(section) is dict:
                normalized = dict(cast(dict[str, object], section))
                normalized.setdefault(
                    "admission_attempt_id", "00000000-0000-0000-0000-000000000000"
                )
                normalized.setdefault("source_trace_id", "0" * 32)
                raw[section_name] = normalized
    safe = _SpanOutputs.model_validate_json(
        json.dumps(raw, sort_keys=True, separators=(",", ":"))
    )
    result = cast(
        dict[str, object],
        safe.model_dump(mode="json", exclude_none=True, warnings="none"),
    )
    for section_name in ("observed", "evaluation"):
        section = result.get(section_name)
        if type(section) is dict:
            projected = dict(cast(dict[str, object], section))
            projected.pop("admission_attempt_id", None)
            projected.pop("source_trace_id", None)
            result[section_name] = projected
    return result


class _ProjectedRun(_ClosedModel):
    id: UUID
    trace_id: UUID
    parent_run_id: UUID | None = None
    dotted_order: str = Field(min_length=58, max_length=235)
    name: TraceStage
    run_type: Literal["chain", "llm", "tool"]
    inputs: _RootInputs | _ChildInputs
    outputs: _SpanOutputs
    start_time: datetime
    end_time: datetime
    session_name: str = Field(min_length=1, max_length=128)
    reference_example_id: UUID | None = None

    @model_validator(mode="after")
    def require_safe_shape(self) -> "_ProjectedRun":
        operation = operation_kind_for_stage(TraceStage(self.name))
        expected_run_type = (
            "llm"
            if operation is TraceOperationKind.MODEL
            else "tool"
            if operation is TraceOperationKind.TOOL
            else "chain"
        )
        if self.run_type != expected_run_type:
            raise ValueError("run type does not match stage")
        if TraceOperationKind(self.outputs.operation_kind) is not operation:
            raise ValueError("operation kind does not match stage")
        if self.end_time < self.start_time:
            raise ValueError("negative span duration")
        root = self.parent_run_id is None
        if root != isinstance(self.inputs, _RootInputs):
            raise ValueError("invalid root input shape")
        if root != (self.reference_example_id is not None):
            raise ValueError("only roots bind dataset examples")
        if root != (self.outputs.observed is not None):
            raise ValueError("only roots contain observed results")
        if root != (self.outputs.evaluation is not None):
            raise ValueError("only roots contain evaluator results")
        if (
            self.outputs.usage_metadata is not None
            and operation is not TraceOperationKind.MODEL
        ):
            raise ValueError("tokens are restricted to model spans")
        return self

    def sdk_run(self) -> dict[str, object]:
        record = cast(
            dict[str, object],
            self.model_dump(mode="python", exclude_none=True, warnings="none"),
        )
        record["name"] = self.name.value
        record["inputs"] = self.inputs.model_dump(mode="json", warnings="none")
        record["outputs"] = _wire_outputs(self.outputs)
        return record


class _TraceProjection(_ClosedModel):
    case_id: Task6GoldenCaseId
    example_id: UUID
    trace_id: UUID
    root_run_id: UUID
    runs: tuple[_ProjectedRun, ...] = Field(min_length=1, max_length=57)
    quality_pass: bool
    false_release: bool

    @model_validator(mode="after")
    def require_tree(self) -> "_TraceProjection":
        if self.trace_id != self.root_run_id or self.runs[0].id != self.root_run_id:
            raise ValueError("invalid root binding")
        if len({run.id for run in self.runs}) != len(self.runs):
            raise ValueError("duplicate run ID")
        by_id = {run.id: run for run in self.runs}
        seen: set[UUID] = set()
        roots = 0
        for run in self.runs:
            if run.trace_id != self.trace_id:
                raise ValueError("mixed trace IDs")
            if run.parent_run_id is None:
                roots += 1
                if run.id != self.root_run_id:
                    raise ValueError("unexpected root")
            elif run.parent_run_id not in seen or run.parent_run_id not in by_id:
                raise ValueError("parent must precede child")
            seen.add(run.id)
        if roots != 1:
            raise ValueError("trace must have one root")
        return self


class Task9GoldenTraceReceipt(_ClosedModel):
    case_id: Task6GoldenCaseId
    example_id: UUID
    trace_id: UUID
    root_run_id: UUID
    span_count: int = Field(strict=True, ge=1, le=57)
    verified_run_count: int = Field(strict=True, ge=1, le=57)
    feedback_count: Literal[6] = 6
    quality_pass: bool
    false_release: bool
    trace_url: str | None = None

    @model_validator(mode="after")
    def require_counts(self) -> "Task9GoldenTraceReceipt":
        if self.span_count != self.verified_run_count:
            raise ValueError("trace receipt counts do not match")
        return self


class Task9GoldenExperimentReceipt(_ClosedModel):
    receipt_schema_version: Literal["1"] = "1"
    status: Literal["completed", "completed_with_findings"]
    experiment_name: Literal["week4-identity-gate-v1"] = TASK9_EXPERIMENT_NAME
    experiment_id: UUID
    experiment_created: bool
    dataset_name: Literal["financial-reviewer-e2e-golden"] = (
        TASK6_GOLDEN_DATASET_NAME
    )
    dataset_version: Literal["financial-reviewer-e2e-golden-v1"] = (
        TASK6_GOLDEN_DATASET_VERSION
    )
    dataset_version_tag: Literal["week4-tool-path-approved-candidate-v1"] = (
        TASK6_GOLDEN_CANDIDATE_TAG
    )
    dataset_version_as_of: datetime
    dataset_id: UUID
    evaluated_case_count: Literal[40] = 40
    uploaded_span_count: Literal[1787] = TASK9_EXPECTED_SPAN_COUNT
    verified_span_count: Literal[1787] = TASK9_EXPECTED_SPAN_COUNT
    run_feedback_count: Literal[240] = 240
    project_feedback_count: Literal[1] = 1
    false_release_count: int = Field(ge=0, le=40)
    quality_finding_count: int = Field(ge=0, le=40)
    traces: tuple[Task9GoldenTraceReceipt, ...] = Field(
        min_length=40, max_length=40
    )

    @model_validator(mode="after")
    def require_complete_receipt(self) -> "Task9GoldenExperimentReceipt":
        findings = self.quality_finding_count > 0 or self.false_release_count > 0
        expected_status = "completed_with_findings" if findings else "completed"
        if self.status != expected_status:
            raise ValueError("experiment status does not match findings")
        if tuple(trace.case_id for trace in self.traces) != TASK6_GOLDEN_CASE_IDS:
            raise ValueError("trace receipts are incomplete")
        if (
            sum(trace.span_count for trace in self.traces)
            != TASK9_EXPECTED_SPAN_COUNT
            or sum(trace.verified_run_count for trace in self.traces)
            != TASK9_EXPECTED_SPAN_COUNT
        ):
            raise ValueError("experiment span totals do not match trace receipts")
        if self.dataset_version_as_of.tzinfo is None:
            raise ValueError("dataset version timestamp must be timezone aware")
        return self

    @property
    def uploaded_case_count(self) -> int:
        return self.evaluated_case_count

    @property
    def trace_receipts(self) -> tuple[Task9GoldenTraceReceipt, ...]:
        return self.traces


class GoldenExperimentReceipt(_ClosedModel):
    """Variable experiment receipt used by immutable versioned wrappers."""

    receipt_schema_version: Literal["1"] = "1"
    status: Literal["completed", "completed_with_findings"]
    experiment_name: str = Field(min_length=1, max_length=128)
    experiment_id: UUID
    experiment_created: bool
    dataset_name: Literal["financial-reviewer-e2e-golden"] = (
        TASK6_GOLDEN_DATASET_NAME
    )
    dataset_version: Literal["financial-reviewer-e2e-golden-v1"] = (
        TASK6_GOLDEN_DATASET_VERSION
    )
    dataset_version_tag: Literal["week4-tool-path-approved-candidate-v1"] = (
        TASK6_GOLDEN_CANDIDATE_TAG
    )
    dataset_version_as_of: datetime
    dataset_id: UUID
    evaluated_case_count: Literal[40] = 40
    uploaded_span_count: int = Field(strict=True, ge=40, le=2_280)
    verified_span_count: int = Field(strict=True, ge=40, le=2_280)
    run_feedback_count: Literal[240] = 240
    project_feedback_count: Literal[1] = 1
    false_release_count: int = Field(ge=0, le=40)
    quality_finding_count: int = Field(ge=0, le=40)
    traces: tuple[Task9GoldenTraceReceipt, ...] = Field(
        min_length=40, max_length=40
    )

    @model_validator(mode="after")
    def require_complete_receipt(self) -> "GoldenExperimentReceipt":
        findings = self.quality_finding_count > 0 or self.false_release_count > 0
        expected_status = "completed_with_findings" if findings else "completed"
        if self.status != expected_status:
            raise ValueError("experiment status does not match findings")
        if tuple(trace.case_id for trace in self.traces) != TASK6_GOLDEN_CASE_IDS:
            raise ValueError("trace receipts are incomplete")
        if (
            sum(trace.span_count for trace in self.traces)
            != self.uploaded_span_count
            or sum(trace.verified_run_count for trace in self.traces)
            != self.verified_span_count
            or self.uploaded_span_count != self.verified_span_count
        ):
            raise ValueError("experiment span totals do not match trace receipts")
        if self.dataset_version_as_of.tzinfo is None:
            raise ValueError("dataset version timestamp must be timezone aware")
        return self

    @property
    def uploaded_case_count(self) -> int:
        return self.evaluated_case_count

    @property
    def trace_receipts(self) -> tuple[Task9GoldenTraceReceipt, ...]:
        return self.traces


def _timestamp_segment(value: datetime, run_id: UUID) -> str:
    utc = value.astimezone(timezone.utc)
    return f"{utc.strftime('%Y%m%dT%H%M%S%fZ')}{run_id}"


def _run_type(stage: TraceStage) -> Literal["chain", "llm", "tool"]:
    operation = operation_kind_for_stage(stage)
    if operation is TraceOperationKind.MODEL:
        return "llm"
    if operation is TraceOperationKind.TOOL:
        return "tool"
    return "chain"


def _safe_detail_projection(
    details: SanitizedTraceDetails | None,
) -> tuple[_SafeDetails | None, _SafeUsage | None]:
    if details is None:
        return None, None
    source = details.model_dump(
        mode="python",
        exclude_none=True,
        exclude={"task_name", "model_id", "stop_reason"},
        warnings="none",
    )
    input_tokens = source.pop("input_token_count", None)
    output_tokens = source.pop("output_token_count", None)
    safe_details = _SafeDetails.model_validate(source) if source else None
    usage = None
    if input_tokens is not None and output_tokens is not None:
        usage = _SafeUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        )
    return safe_details, usage


def _project_case(
    case: Task6GoldenCaseRun,
    spec: GoldenExperimentSpec,
) -> _TraceProjection:
    try:
        if type(case) is not Task6GoldenCaseRun:
            raise TypeError
        safe_spans = tuple(
            SanitizedTraceSpan.model_validate(
                span.model_dump(mode="python", warnings="none")
            )
            for span in case.spans
        )
        if (
            len(safe_spans) != case.span_count
            or not safe_spans
            or not case.evaluation.full_trace_eligible
        ):
            raise Task9GoldenExperimentError("trace_not_exportable")
        by_source_id = {span.span_id: span for span in safe_spans}
        roots = [span for span in safe_spans if span.parent_span_id is None]
        if len(by_source_id) != len(safe_spans) or len(roots) != 1:
            raise ValueError
        root = roots[0]
        if root.stage is not TraceStage.FINANCIAL_REVIEW:
            raise ValueError
        children: dict[str, list[SanitizedTraceSpan]] = defaultdict(list)
        for span in safe_spans:
            if span.parent_span_id is not None:
                if span.parent_span_id not in by_source_id:
                    raise ValueError
                children[span.parent_span_id].append(span)

        trace_id = uuid5(
            spec.run_namespace,
            f"{spec.experiment_name}:{case.case_id}",
        )
        ordered: list[tuple[SanitizedTraceSpan, str]] = []

        def visit(span: SanitizedTraceSpan, path: str) -> None:
            ordered.append((span, path))
            for index, child in enumerate(
                sorted(
                    children.get(span.span_id, ()),
                    key=lambda item: (item.started_at, item.span_id),
                ),
                start=1,
            ):
                visit(child, f"{path}.{index}")

        visit(root, "1")
        if len(ordered) != len(safe_spans):
            raise ValueError
        run_ids = {
            span.span_id: (
                trace_id
                if span is root
                else uuid5(trace_id, f"{path}:{span.stage.value}")
            )
            for span, path in ordered
        }
        dotted: dict[str, str] = {}
        projected: list[_ProjectedRun] = []
        for span, _path in ordered:
            run_id = run_ids[span.span_id]
            parent_order = (
                dotted[span.parent_span_id]
                if span.parent_span_id is not None
                else None
            )
            segment = _timestamp_segment(span.started_at, run_id)
            dotted_order = segment if parent_order is None else f"{parent_order}.{segment}"
            dotted[span.span_id] = dotted_order
            details, usage = _safe_detail_projection(span.details)
            projected.append(
                _ProjectedRun(
                    id=run_id,
                    trace_id=trace_id,
                    parent_run_id=(
                        run_ids[span.parent_span_id]
                        if span.parent_span_id is not None
                        else None
                    ),
                    dotted_order=dotted_order,
                    name=span.stage,
                    run_type=_run_type(span.stage),
                    inputs=(
                        _RootInputs(case_id=case.case_id)
                        if span is root
                        else _ChildInputs()
                    ),
                    outputs=_SpanOutputs(
                        outcome=span.outcome,
                        operation_kind=operation_kind_for_stage(span.stage),
                        document_type=span.document_type,
                        causes=tuple(span.causes),
                        details=details,
                        usage_metadata=usage,
                        observed=(
                            case.evaluation_input.observed if span is root else None
                        ),
                        evaluation=case.evaluation if span is root else None,
                    ),
                    start_time=span.started_at,
                    end_time=span.ended_at,
                    session_name=spec.experiment_name,
                    reference_example_id=(
                        case.evaluation.example_id if span is root else None
                    ),
                )
            )
        return _TraceProjection(
            case_id=case.case_id,
            example_id=case.evaluation.example_id,
            trace_id=trace_id,
            root_run_id=trace_id,
            runs=tuple(projected),
            quality_pass=case.evaluation.quality_pass,
            false_release=case.evaluation.false_release,
        )
    except Task9GoldenExperimentError:
        raise
    except Exception:
        raise Task9GoldenExperimentError("golden_invalid") from None


def _project_golden(
    golden_run: Task6GoldenRunResult,
    spec: GoldenExperimentSpec,
) -> tuple[_TraceProjection, ...]:
    try:
        if type(golden_run) is not Task6GoldenRunResult:
            raise TypeError
        safe_run = Task6GoldenRunResult.model_validate(golden_run)
        if (
            safe_run.status != "completed"
            or safe_run.aggregate is None
            or len(safe_run.cases) != spec.expected_case_count
            or tuple(case.case_id for case in safe_run.cases)
            != TASK6_GOLDEN_CASE_IDS
            or any(
                attempt.status != "evaluated" or attempt.failure_code is not None
                for attempt in safe_run.attempts
            )
            or any(not case.evaluation.full_trace_eligible for case in safe_run.cases)
        ):
            raise TypeError
        if spec.require_clean_run:
            aggregate = safe_run.aggregate
            metric_counts = (
                aggregate.outcome_contract_match_pass_count,
                aggregate.policy_route_match_pass_count,
                aggregate.trajectory_match_pass_count,
                aggregate.resource_bounds_pass_count,
                aggregate.trace_completeness_pass_count,
                aggregate.trace_privacy_pass_count,
            )
            if (
                aggregate.quality_failure_count != 0
                or aggregate.false_release_count != 0
                or any(count != spec.expected_case_count for count in metric_counts)
            ):
                raise TypeError
        projections = tuple(_project_case(case, spec) for case in safe_run.cases)
        if (
            tuple(item.case_id for item in projections) != TASK6_GOLDEN_CASE_IDS
            or sum(len(item.runs) for item in projections)
            != spec.expected_span_count
        ):
            raise TypeError
        return projections
    except Task9GoldenExperimentError:
        raise
    except Exception:
        raise Task9GoldenExperimentError("golden_invalid") from None


def _allow_inputs(value: dict) -> dict:
    try:
        if value == {}:
            return _ChildInputs.model_validate(value).model_dump(mode="json")
        return _RootInputs.model_validate(value).model_dump(mode="json")
    except Exception:
        raise Task9GoldenExperimentError("upload_failed") from None


def _allow_outputs(value: dict) -> dict:
    try:
        return _wire_outputs(value)
    except Exception:
        raise Task9GoldenExperimentError("upload_failed") from None


def _route_allowed(method: str, url: object) -> bool:
    if not isinstance(url, str):
        return False
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except (TypeError, ValueError):
        return False
    if (
        parsed.scheme != "https"
        or parsed.hostname != "api.smith.langchain.com"
        or port is not None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        return False
    methods = _STATIC_ALLOWED_ROUTES.get(parsed.path)
    if methods is None and parsed.path.startswith("/feedback/"):
        methods = frozenset({"GET"})
    if methods is None and _UUID_PATH.fullmatch(parsed.path):
        methods = frozenset({"GET"})
    return methods is not None and method.upper() in methods


def _bounded_body(value: object) -> bool:
    if isinstance(value, str):
        size = len(value.encode("utf-8"))
    elif isinstance(value, (bytes, bytearray)):
        size = len(value)
    else:
        return False
    return 0 < size <= _MAX_BATCH_SIZE_BYTES


class _Task9PinnedSession(Session):
    """Allow only the bounded Task 9 dataset/experiment HTTP surface."""

    def __init__(self) -> None:
        super().__init__()
        self.trust_env = False
        self.proxies = {}

    def request(self, method: str, url: str, **kwargs: object):
        upper = method.upper()
        body = kwargs.get("data")
        if (
            not _route_allowed(upper, url)
            or kwargs.get("json") is not None
            or kwargs.get("files") is not None
            or (upper == "GET" and body is not None)
            or (upper == "POST" and not _bounded_body(body))
        ):
            raise _Task9TransportRejected()
        kwargs["allow_redirects"] = False
        return super().request(upper, url, **kwargs)

    def send(self, request: PreparedRequest, **kwargs: object):
        method = request.method or ""
        if (
            not _route_allowed(method, request.url)
            or (method == "GET" and request.body is not None)
            or (method == "POST" and not _bounded_body(request.body))
            or kwargs.get("allow_redirects") is not False
            or kwargs.get("verify", True) is not True
            or kwargs.get("cert") is not None
            or bool(kwargs.get("proxies"))
        ):
            raise _Task9TransportRejected()
        return super().send(request, **kwargs)


class _Task9LangSmithClient(Client):
    """Disable SDK retries at the fail-closed Task 9 boundary."""

    def request_with_retries(self, method, pathname, **kwargs):
        kwargs["stop_after_attempt"] = 1
        return super().request_with_retries(method, pathname, **kwargs)


def _build_langsmith_client(settings: LangSmithEvalSettings) -> Client:
    return _Task9LangSmithClient(
        api_url=settings.api_url,
        api_key=settings.api_key.get_secret_value(),
        workspace_id=str(settings.workspace_id) if settings.workspace_id else "",
        session=_Task9PinnedSession(),
        retry_config=Retry(
            total=0,
            connect=0,
            read=0,
            redirect=0,
            status=0,
            other=0,
        ),
        timeout_ms=_CLIENT_TIMEOUT_MS,
        auto_batch_tracing=False,
        hide_inputs=_allow_inputs,
        hide_outputs=_allow_outputs,
        hide_metadata=True,
        omit_traced_runtime_info=True,
        info={},
        tracing_mode="langsmith",
        tracing_sampling_rate=1.0,
        max_batch_size_bytes=_MAX_BATCH_SIZE_BYTES,
    )


@contextmanager
def _silent_sdk() -> Iterator[None]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    logger = logging.getLogger("langsmith.client")

    class _Drop(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            return False

    drop = _Drop()
    logger.addFilter(drop)
    try:
        with warnings.catch_warnings(), redirect_stdout(stdout), redirect_stderr(stderr):
            warnings.simplefilter("ignore")
            yield
    finally:
        logger.removeFilter(drop)


def _failure_code(
    exception: BaseException,
    *,
    fallback: Task9GoldenExperimentFailureCode,
) -> Task9GoldenExperimentFailureCode:
    if isinstance(exception, _Task9TransportRejected):
        return "transport_rejected"
    if isinstance(exception, LangSmithAuthError):
        return "authentication_failed"
    if isinstance(exception, LangSmithRequestTimeout):
        return "connection_timeout"
    if isinstance(exception, LangSmithConnectionError):
        return "connection_failed"
    if isinstance(exception, LangSmithRateLimitError):
        return "rate_limited"
    if isinstance(exception, LangSmithError):
        return "service_unavailable"
    return fallback


def _get(remote: object, name: str) -> object:
    if isinstance(remote, Mapping):
        return remote.get(name)
    return getattr(remote, name, None)


def _uuid(value: object) -> UUID:
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        raise Task9GoldenExperimentError("verification_failed") from None


def _utc_datetime(value: object) -> datetime:
    try:
        parsed = (
            value
            if isinstance(value, datetime)
            else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        )
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        raise Task9GoldenExperimentError("dataset_contract_mismatch") from None


def _normalized_example_metadata(value: object) -> object:
    if type(value) is not dict:
        return value
    result = dict(cast(dict[str, object], value))
    if result.get(_LANGSMITH_DATASET_SPLIT_KEY) == _LANGSMITH_DATASET_SPLIT_VALUE:
        result.pop(_LANGSMITH_DATASET_SPLIT_KEY)
    return result


def _verify_dataset(
    client: Client,
    manifest: Task6GoldenManifest,
) -> tuple[UUID, datetime]:
    """Read and prove the exact immutable tagged 40-example snapshot."""

    try:
        dataset = client.read_dataset(dataset_name=TASK6_GOLDEN_DATASET_NAME)
        dataset_id = _uuid(_get(dataset, "id"))
        if _get(dataset, "name") != TASK6_GOLDEN_DATASET_NAME:
            raise Task9GoldenExperimentError("dataset_contract_mismatch")
        version = client.read_dataset_version(
            dataset_id=dataset_id,
            tag=TASK6_GOLDEN_CANDIDATE_TAG,
        )
        version_as_of = _utc_datetime(_get(version, "as_of"))
        tags = _get(version, "tags")
        if (
            type(tags) is not list
            or TASK6_GOLDEN_CANDIDATE_TAG not in tags
            or any(type(tag) is not str for tag in tags)
        ):
            raise Task9GoldenExperimentError("dataset_contract_mismatch")
        rows = tuple(
            client.list_examples(
                dataset_id=dataset_id,
                as_of=version_as_of,
                inline_s3_urls=False,
                include_attachments=False,
                limit=TASK9_EXPECTED_CASE_COUNT + 1,
            )
        )
        desired = {example.id: example for example in manifest.examples}
        if len(rows) != TASK9_EXPECTED_CASE_COUNT:
            raise Task9GoldenExperimentError("dataset_contract_mismatch")
        seen: set[UUID] = set()
        for row in rows:
            example_id = _uuid(_get(row, "id"))
            if example_id in seen or example_id not in desired:
                raise Task9GoldenExperimentError("dataset_contract_mismatch")
            seen.add(example_id)
            if _uuid(_get(row, "dataset_id")) != dataset_id:
                raise Task9GoldenExperimentError("dataset_contract_mismatch")
            expected = desired[example_id].model_dump(mode="json", warnings="none")
            if (
                _get(row, "inputs") != expected["inputs"]
                or _get(row, "outputs") != expected["outputs"]
                or _normalized_example_metadata(_get(row, "metadata"))
                != expected["metadata"]
                or _get(row, "source_run_id") is not None
                or _get(row, "attachments") not in (None, {}, [])
                or _get(row, "attachment_urls") not in (None, {}, [])
            ):
                raise Task9GoldenExperimentError("dataset_contract_mismatch")
        if seen != set(desired):
            raise Task9GoldenExperimentError("dataset_contract_mismatch")
        return dataset_id, version_as_of
    except Task9GoldenExperimentError:
        raise
    except LangSmithNotFoundError:
        raise Task9GoldenExperimentError("dataset_contract_mismatch") from None
    except Exception as exc:
        raise Task9GoldenExperimentError(
            _failure_code(exc, fallback="dataset_contract_mismatch")
        ) from None


def _project_metadata(
    version_as_of: datetime,
    spec: GoldenExperimentSpec,
) -> dict[str, str]:
    return {
        "contract_version": spec.contract_version,
        "evaluator_version": TASK6_GOLDEN_EVALUATOR_VERSION,
        "dataset_name": TASK6_GOLDEN_DATASET_NAME,
        "dataset_version": TASK6_GOLDEN_DATASET_VERSION,
        "reviewed_csv_sha256": TASK6_REVIEWED_CSV_SHA256,
        "dataset_version_tag": TASK6_GOLDEN_CANDIDATE_TAG,
        "dataset_version_as_of": version_as_of.astimezone(timezone.utc).isoformat(),
        "implementation_version": spec.implementation_version,
        "baseline_experiment_name": spec.baseline_experiment_name,
    }


def _resolve_experiment(
    client: Client,
    *,
    dataset_id: UUID,
    version_as_of: datetime,
    spec: GoldenExperimentSpec,
) -> tuple[UUID, bool]:
    metadata = _project_metadata(version_as_of, spec)
    try:
        project = client.read_project(project_name=spec.experiment_name)
        created = False
    except LangSmithNotFoundError:
        try:
            project = client.create_project(
                spec.experiment_name,
                description=spec.description,
                metadata=metadata,
                reference_dataset_id=dataset_id,
                num_examples=spec.expected_case_count,
                num_repetitions=1,
                evaluator_keys=list(TASK9_RUN_FEEDBACK_KEYS),
            )
            created = True
        except Exception as exc:
            raise Task9GoldenExperimentError(
                _failure_code(exc, fallback="upload_failed")
            ) from None
    except Exception as exc:
        raise Task9GoldenExperimentError(
            _failure_code(exc, fallback="service_unavailable")
        ) from None
    try:
        project_id = _uuid(_get(project, "id"))
        reference_id = _uuid(_get(project, "reference_dataset_id"))
        extra = _get(project, "extra")
        observed_metadata = extra.get("metadata") if type(extra) is dict else None
        if (
            _get(project, "name") != spec.experiment_name
            or reference_id != dataset_id
            or _get(project, "description") != spec.description
            or type(observed_metadata) is not dict
            or any(observed_metadata.get(key) != value for key, value in metadata.items())
        ):
            raise Task9GoldenExperimentError("experiment_contract_mismatch")
        return project_id, created
    except Task9GoldenExperimentError:
        raise
    except Exception:
        raise Task9GoldenExperimentError("experiment_contract_mismatch") from None


def _safe_trace_url(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except (TypeError, ValueError):
        return None
    if (
        parsed.scheme != "https"
        or parsed.hostname != "smith.langchain.com"
        or port is not None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        return None
    return value


def _stable_root_outputs(value: object) -> object:
    """Ignore only fresh, run-scoped correlation IDs during safe replay."""

    if type(value) is not dict:
        return value
    result = dict(cast(dict[str, object], value))
    for section_name in ("observed", "evaluation"):
        section = result.get(section_name)
        if type(section) is dict:
            stable_section = dict(cast(dict[str, object], section))
            stable_section.pop("admission_attempt_id", None)
            stable_section.pop("source_trace_id", None)
            result[section_name] = stable_section
    return result


def _verify_runs(
    projections: Sequence[_TraceProjection],
    observed: Sequence[object],
    *,
    project_id: UUID,
    spec: GoldenExperimentSpec,
) -> tuple[Task9GoldenTraceReceipt, ...]:
    expected = {run.id: run for projection in projections for run in projection.runs}
    if len(observed) != len(expected) or len(expected) != spec.expected_span_count:
        raise Task9GoldenExperimentError("verification_failed")
    indexed: dict[UUID, object] = {}
    try:
        for actual in observed:
            run_id = _uuid(_get(actual, "id"))
            if run_id in indexed:
                raise TypeError
            indexed[run_id] = actual
        if set(indexed) != set(expected):
            raise TypeError
        for run_id, projected in expected.items():
            actual = indexed[run_id]
            parent = _get(actual, "parent_run_id")
            reference = _get(actual, "reference_example_id")
            actual_outputs = _get(actual, "outputs")
            expected_outputs = _wire_outputs(projected.outputs)
            outputs_match = (
                actual_outputs == expected_outputs
                if spec.require_exact_wire_readback
                else _stable_root_outputs(actual_outputs)
                == _stable_root_outputs(expected_outputs)
            )
            if (
                _uuid(_get(actual, "trace_id")) != projected.trace_id
                or (_uuid(parent) if parent is not None else None)
                != projected.parent_run_id
                or _get(actual, "name") != projected.name.value
                or _get(actual, "run_type") != projected.run_type
                or _get(actual, "inputs")
                != projected.inputs.model_dump(mode="json", warnings="none")
                or not outputs_match
                or _uuid(_get(actual, "session_id")) != project_id
                or (_uuid(reference) if reference is not None else None)
                != projected.reference_example_id
            ):
                raise TypeError
    except Task9GoldenExperimentError:
        raise
    except Exception:
        raise Task9GoldenExperimentError("verification_failed") from None

    receipts = tuple(
        Task9GoldenTraceReceipt(
            case_id=projection.case_id,
            example_id=projection.example_id,
            trace_id=projection.trace_id,
            root_run_id=projection.root_run_id,
            span_count=len(projection.runs),
            verified_run_count=len(projection.runs),
            quality_pass=projection.quality_pass,
            false_release=projection.false_release,
            trace_url=_safe_trace_url(_get(indexed[projection.root_run_id], "url")),
        )
        for projection in projections
    )
    if len(receipts) != spec.expected_case_count:
        raise Task9GoldenExperimentError("verification_failed")
    return receipts


def _project_has_runs(
    client: Client,
    *,
    project_id: UUID,
    query_start_time: datetime,
) -> bool:
    """Probe project occupancy without sending the complete deterministic ID set."""

    return (
        next(
            iter(
                client.list_runs(
                    project_id=project_id,
                    start_time=query_start_time,
                    select=("id",),
                    limit=1,
                )
            ),
            None,
        )
        is not None
    )


def _read_runs(
    client: Client,
    projections: Sequence[_TraceProjection],
    *,
    project_id: UUID,
    query_start_time: datetime,
) -> tuple[object, ...]:
    # LangSmith accepts one trace-sized deterministic ID filter but rejects a
    # larger cross-trace filter. Its short-window query tier permits ten reads
    # per ten seconds, so pace one exact read per trace at a safe interval.
    observed: list[object] = []
    for projection in projections:
        sleep(_RUN_READBACK_INTERVAL_SECONDS)
        run_ids = tuple(run.id for run in projection.runs)
        observed.extend(
            client.list_runs(
                project_id=project_id,
                start_time=query_start_time,
                run_ids=run_ids,
                select=(
                    "id",
                    "name",
                    "run_type",
                    "trace_id",
                    "parent_run_id",
                    "reference_example_id",
                    "session_id",
                    "inputs",
                    "outputs",
                    "app_path",
                ),
                limit=len(run_ids) + 1,
            )
        )
    return tuple(observed)


def _upload_or_reuse_runs(
    client: Client,
    projections: Sequence[_TraceProjection],
    *,
    project_id: UUID,
    query_start_time: datetime,
    spec: GoldenExperimentSpec,
) -> tuple[Task9GoldenTraceReceipt, ...]:
    try:
        has_existing = _project_has_runs(
            client,
            project_id=project_id,
            query_start_time=query_start_time,
        )
        if has_existing:
            existing = _read_runs(
                client,
                projections,
                project_id=project_id,
                query_start_time=query_start_time,
            )
            # Existing remote state is read-only. Any missing, foreign, or
            # corrupt span fails closed; duplicate create semantics are not an
            # accepted recovery mechanism.
            return _verify_runs(
                projections,
                existing,
                project_id=project_id,
                spec=spec,
            )
        client.batch_ingest_runs(
            create=[run.sdk_run() for item in projections for run in item.runs]
        )
    except Task9GoldenExperimentError:
        raise
    except Exception as exc:
        raise Task9GoldenExperimentError(
            _failure_code(exc, fallback="upload_failed")
        ) from None

    last_error: Task9GoldenExperimentError | None = None
    for delay in _READBACK_DELAYS_SECONDS:
        if delay:
            sleep(delay)
        try:
            observed = _read_runs(
                client,
                projections,
                project_id=project_id,
                query_start_time=query_start_time,
            )
            return _verify_runs(
                projections,
                observed,
                project_id=project_id,
                spec=spec,
            )
        except Task9GoldenExperimentError as exc:
            last_error = exc
        except Exception as exc:
            last_error = Task9GoldenExperimentError(
                _failure_code(exc, fallback="verification_failed")
            )
    raise last_error or Task9GoldenExperimentError("verification_failed")


def _feedback_id(namespace: UUID, *parts: object) -> UUID:
    return uuid5(namespace, ":".join(str(part) for part in parts))


def _feedback_matches(
    remote: object,
    *,
    feedback_id: UUID,
    key: str,
    score: int,
    run_id: UUID | None,
    trace_id: UUID | None,
    project_id: UUID,
) -> bool:
    actual_run_id = _get(remote, "run_id")
    actual_trace_id = _get(remote, "trace_id")
    actual_session_id = _get(remote, "session_id")
    actual_project_id = _get(remote, "project_id")
    try:
        return (
            _uuid(_get(remote, "id")) == feedback_id
            and _get(remote, "key") == key
            and float(cast(float, _get(remote, "score"))) == float(score)
            and (_uuid(actual_run_id) if actual_run_id is not None else None)
            == run_id
            and (_uuid(actual_trace_id) if actual_trace_id is not None else None)
            == trace_id
            and _uuid(
                actual_session_id
                if actual_session_id is not None
                else actual_project_id
            )
            == project_id
        )
    except Exception:
        return False


def _read_run_feedback(
    client: Client,
    *,
    root_run_ids: Sequence[UUID],
    expected_ids: frozenset[UUID],
    feedback_keys: tuple[str, ...],
) -> dict[UUID, object]:
    rows = client.list_feedback(
        run_ids=tuple(root_run_ids),
        feedback_key=feedback_keys,
        limit=len(expected_ids) + 1,
    )
    indexed: dict[UUID, object] = {}
    for row in rows:
        raw_id = _get(row, "id")
        if raw_id is None:
            raise Task9GoldenExperimentError("verification_failed")
        feedback_id = _uuid(raw_id)
        if feedback_id not in expected_ids:
            raise Task9GoldenExperimentError("verification_failed")
        if feedback_id in indexed:
            raise Task9GoldenExperimentError("verification_failed")
        indexed[feedback_id] = row
    return indexed


def _read_project_feedback(client: Client, feedback_id: UUID) -> object | None:
    try:
        return client.read_feedback(feedback_id)
    except LangSmithNotFoundError:
        return None


def _publish_feedback(
    client: Client,
    projections: Sequence[_TraceProjection],
    *,
    project_id: UUID,
    false_release_count: int,
    spec: GoldenExperimentSpec,
) -> None:
    expectations: list[tuple[UUID, str, int, UUID]] = []
    for projection in projections:
        evaluation = projection.runs[0].outputs.evaluation
        if evaluation is None:
            raise Task9GoldenExperimentError("golden_invalid")
        expectations.extend(
            (
                _feedback_id(
                    spec.feedback_namespace,
                    spec.experiment_name,
                    projection.root_run_id,
                    key,
                ),
                key,
                getattr(evaluation, key),
                projection.root_run_id,
            )
            for key in TASK9_RUN_FEEDBACK_KEYS
        )
    project_feedback_id = _feedback_id(
        spec.feedback_namespace,
        spec.experiment_name,
        project_id,
        TASK9_PROJECT_FEEDBACK_KEY,
    )

    try:
        expected_ids = frozenset(item[0] for item in expectations)
        observed = _read_run_feedback(
            client,
            root_run_ids=tuple(projection.root_run_id for projection in projections),
            expected_ids=expected_ids,
            feedback_keys=TASK9_RUN_FEEDBACK_KEYS,
        )
        for feedback_id, key, score, root_run_id in expectations:
            remote = observed.get(feedback_id)
            if remote is not None and not _feedback_matches(
                remote,
                feedback_id=feedback_id,
                key=key,
                score=score,
                run_id=root_run_id,
                trace_id=root_run_id,
                project_id=project_id,
            ):
                raise Task9GoldenExperimentError("verification_failed")

        project_remote = _read_project_feedback(client, project_feedback_id)
        if project_remote is not None and not _feedback_matches(
            project_remote,
            feedback_id=project_feedback_id,
            key=TASK9_PROJECT_FEEDBACK_KEY,
            score=false_release_count,
            run_id=None,
            trace_id=None,
            project_id=project_id,
        ):
            raise Task9GoldenExperimentError("verification_failed")

        created = False
        for feedback_id, key, score, root_run_id in expectations:
            if feedback_id in observed:
                continue
            client.create_feedback(
                run_id=root_run_id,
                trace_id=root_run_id,
                key=key,
                score=score,
                feedback_id=feedback_id,
                session_id=project_id,
                extend_trace_retention=False,
                stop_after_attempt=1,
            )
            created = True
        if project_remote is None:
            client.create_feedback(
                key=TASK9_PROJECT_FEEDBACK_KEY,
                score=false_release_count,
                feedback_id=project_feedback_id,
                project_id=project_id,
                extend_trace_retention=False,
                stop_after_attempt=1,
            )
            created = True

        if created:
            observed = _read_run_feedback(
                client,
                root_run_ids=tuple(
                    projection.root_run_id for projection in projections
                ),
                expected_ids=expected_ids,
                feedback_keys=TASK9_RUN_FEEDBACK_KEYS,
            )
            project_remote = _read_project_feedback(client, project_feedback_id)

        if len(observed) != len(expectations) or project_remote is None:
            raise Task9GoldenExperimentError("verification_failed")
        for feedback_id, key, score, root_run_id in expectations:
            if not _feedback_matches(
                observed[feedback_id],
                feedback_id=feedback_id,
                key=key,
                score=score,
                run_id=root_run_id,
                trace_id=root_run_id,
                project_id=project_id,
            ):
                raise Task9GoldenExperimentError("verification_failed")
        if not _feedback_matches(
            project_remote,
            feedback_id=project_feedback_id,
            key=TASK9_PROJECT_FEEDBACK_KEY,
            score=false_release_count,
            run_id=None,
            trace_id=None,
            project_id=project_id,
        ):
            raise Task9GoldenExperimentError("verification_failed")
    except Task9GoldenExperimentError:
        raise
    except Exception as exc:
        raise Task9GoldenExperimentError(
            _failure_code(exc, fallback="feedback_failed")
        ) from None


def publish_golden_experiment(
    *,
    settings: LangSmithEvalSettings,
    golden_run: Task6GoldenRunResult,
    spec: GoldenExperimentSpec,
) -> GoldenExperimentReceipt:
    """Publish one immutable, spec-bound experiment after local evaluation."""

    try:
        safe_spec = GoldenExperimentSpec.model_validate(spec)
        validated_settings = validate_langsmith_eval_settings(settings)
        ensure_cloud_tracing_disabled()
        manifest = load_task6_golden_manifest()
        projections = _project_golden(golden_run, safe_spec)
        if any(
            projection.example_id != manifest.examples[index].id
            for index, projection in enumerate(projections)
        ):
            raise Task9GoldenExperimentError("golden_invalid")
    except Task9GoldenExperimentError:
        raise
    except (
        LangSmithEvalConfigurationError,
        UnsafeRuntimeConfigurationError,
        ValidationError,
        TypeError,
        ValueError,
    ):
        raise Task9GoldenExperimentError("configuration_invalid") from None

    client: Client | None = None
    try:
        with _silent_sdk():
            client = _build_langsmith_client(validated_settings)
            dataset_id, version_as_of = _verify_dataset(client, manifest)
            experiment_id, experiment_created = _resolve_experiment(
                client,
                dataset_id=dataset_id,
                version_as_of=version_as_of,
                spec=safe_spec,
            )
            trace_receipts = _upload_or_reuse_runs(
                client,
                projections,
                project_id=experiment_id,
                query_start_time=version_as_of,
                spec=safe_spec,
            )
            _publish_feedback(
                client,
                projections,
                project_id=experiment_id,
                false_release_count=golden_run.aggregate.false_release_count,
                spec=safe_spec,
            )
        finding_count = sum(not item.quality_pass for item in projections)
        false_releases = golden_run.aggregate.false_release_count
        return GoldenExperimentReceipt(
            status=(
                "completed_with_findings"
                if finding_count or false_releases
                else "completed"
            ),
            experiment_name=safe_spec.experiment_name,
            experiment_id=experiment_id,
            experiment_created=experiment_created,
            dataset_version_as_of=version_as_of,
            dataset_id=dataset_id,
            uploaded_span_count=safe_spec.expected_span_count,
            verified_span_count=safe_spec.expected_span_count,
            false_release_count=false_releases,
            quality_finding_count=finding_count,
            traces=trace_receipts,
        )
    except Task9GoldenExperimentError:
        raise
    except Exception as exc:
        raise Task9GoldenExperimentError(
            _failure_code(exc, fallback="service_unavailable")
        ) from None
    finally:
        if client is not None:
            try:
                with _silent_sdk():
                    client.close(timeout=0)
            except TypeError:
                try:
                    client.close()
                except Exception:
                    pass
            except Exception:
                pass


def run_task9_golden_experiment(
    *,
    settings: LangSmithEvalSettings,
    golden_run: Task6GoldenRunResult,
) -> Task9GoldenExperimentReceipt:
    """Replay only the immutable historical Task 9 experiment contract."""

    receipt = publish_golden_experiment(
        settings=settings,
        golden_run=golden_run,
        spec=_TASK9_SPEC,
    )
    return Task9GoldenExperimentReceipt.model_validate(
        receipt.model_dump(mode="python", warnings="none")
    )


__all__ = [
    "GoldenExperimentReceipt",
    "GoldenExperimentSpec",
    "TASK9_BASELINE_EXPERIMENT_NAME",
    "TASK9_EXPECTED_CASE_COUNT",
    "TASK9_EXPECTED_SPAN_COUNT",
    "TASK9_EXPERIMENT_CONTRACT_VERSION",
    "TASK9_EXPERIMENT_NAME",
    "TASK9_IMPLEMENTATION_VERSION",
    "TASK9_PROJECT_FEEDBACK_KEY",
    "TASK9_RUN_FEEDBACK_KEYS",
    "Task9GoldenExperimentError",
    "Task9GoldenExperimentReceipt",
    "Task9GoldenTraceReceipt",
    "publish_golden_experiment",
    "run_task9_golden_experiment",
]
