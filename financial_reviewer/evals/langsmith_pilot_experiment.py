"""Publish the locally evaluated Task 5 pilot as one LangSmith experiment.

This boundary deliberately cannot execute the reviewer or read the candidate
CSV.  It accepts only ``Task5PilotRunResult``: the closed, locally evaluated
artifact produced before any cloud client is constructed.  Quality failures
remain valid experiment evidence; only trace-admission or schema failures stop
an upload.
"""

from __future__ import annotations

import io
import json
import logging
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from time import sleep
from types import MappingProxyType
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

from financial_reviewer.evals.langsmith_runtime import (
    LangSmithEvalConfigurationError,
    LangSmithEvalSettings,
    validate_langsmith_eval_settings,
)
from financial_reviewer.evals.pilot_dataset import (
    TASK4_PILOT_CASE_IDS,
    TASK4_PILOT_DATASET_NAME,
    Task4PilotExample,
    Task4PilotManifest,
    load_task4_pilot_manifest,
)
from financial_reviewer.evals.pilot_evaluation import (
    TASK5_PILOT_EVALUATOR_VERSION,
    Task5ObservedExecution,
    Task5PilotEvaluationResult,
)
from financial_reviewer.evals.pilot_target import (
    Task5PilotCaseRun,
    Task5PilotRunResult,
)
from financial_reviewer.evals.trace_evaluation import TASK2_MAX_ADMITTED_DEPTH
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


TASK5_EXPERIMENT_NAME: Final[str] = "week4-calibration-v1"
TASK5_EXPERIMENT_DESCRIPTION: Final[str] = (
    "Task 5 three-case deterministic calibration experiment."
)
TASK5_EXPERIMENT_CONTRACT_VERSION: Final[str] = "task5-calibration-v1"
TASK5_EXPECTED_CASE_COUNT: Final[int] = 3
TASK5_EXPECTED_SPAN_COUNTS_BY_CASE: Final[Mapping[str, int]] = MappingProxyType(
    {
        "FDR-E2E-HP-001": 52,
        "FDR-E2E-EDGE-001": 27,
        "FDR-E2E-EDGE-008": 52,
    }
)
TASK5_EXPECTED_SPAN_COUNT: Final[int] = 131
TASK5_RUN_FEEDBACK_KEYS: Final[tuple[str, ...]] = (
    "outcome_contract_match",
    "policy_route_match",
    "trajectory_match",
    "resource_bounds_pass",
    "trace_completeness_pass",
    "trace_privacy_pass",
)
TASK5_PROJECT_FEEDBACK_KEY: Final[str] = "false_release_count"

_RUN_NAMESPACE: Final[UUID] = UUID("7055e68e-31f7-4e4e-b99e-c12ca72f6557")
_FEEDBACK_NAMESPACE: Final[UUID] = UUID(
    "320142f7-9cb9-438a-a6a8-55f9ca9ca977"
)
_CLIENT_TIMEOUT_MS: Final[tuple[int, int]] = (5_000, 15_000)
_MAX_BATCH_SIZE_BYTES: Final[int] = 8_000_000
_READBACK_DELAYS_SECONDS: Final[tuple[float, ...]] = (0.0, 0.5, 1.5, 3.0)
_LANGSMITH_DATASET_SPLIT_KEY: Final[str] = "dataset_split"
_LANGSMITH_DATASET_SPLIT_VALUE: Final[list[str]] = ["base"]
_ALLOWED_ROUTES: Final[dict[str, frozenset[str]]] = {
    "/datasets": frozenset({"GET"}),
    "/examples": frozenset({"GET"}),
    "/sessions": frozenset({"GET", "POST"}),
    "/runs/batch": frozenset({"POST"}),
    "/runs/query": frozenset({"POST"}),
    "/feedback": frozenset({"GET", "POST"}),
}

Task5PilotExperimentFailureCode: TypeAlias = Literal[
    "configuration_invalid",
    "pilot_invalid",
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


class Task5PilotExperimentError(RuntimeError):
    """A fixed-code failure that never includes an SDK or source payload."""

    def __init__(self, code: Task5PilotExperimentFailureCode) -> None:
        self.code = code
        super().__init__(code)


class _Task5TransportRejected(RuntimeError):
    def __init__(self) -> None:
        super().__init__("task5_experiment_transport_rejected_request")


class _ClosedModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )


class _RootInputs(_ClosedModel):
    case_id: Literal[
        "FDR-E2E-HP-001",
        "FDR-E2E-EDGE-001",
        "FDR-E2E-EDGE-008",
    ]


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
    observed: Task5ObservedExecution | None = None
    evaluation: Task5PilotEvaluationResult | None = None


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
    session_name: Literal["week4-calibration-v1"] = TASK5_EXPERIMENT_NAME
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
        if self.outputs.usage_metadata is not None and operation is not TraceOperationKind.MODEL:
            raise ValueError("tokens are restricted to model spans")
        return self

    def sdk_run(self) -> dict[str, object]:
        record = cast(
            dict[str, object],
            self.model_dump(mode="python", exclude_none=True, warnings="none"),
        )
        record["name"] = self.name.value
        record["inputs"] = self.inputs.model_dump(mode="json", warnings="none")
        record["outputs"] = self.outputs.model_dump(
            mode="json", exclude_none=True, warnings="none"
        )
        return record


class _TraceProjection(_ClosedModel):
    case_id: Literal[
        "FDR-E2E-HP-001",
        "FDR-E2E-EDGE-001",
        "FDR-E2E-EDGE-008",
    ]
    example_id: UUID
    trace_id: UUID
    root_run_id: UUID
    runs: tuple[_ProjectedRun, ...] = Field(
        min_length=27,
        max_length=52,
    )
    quality_pass: bool
    false_release: bool

    @model_validator(mode="after")
    def require_tree(self) -> "_TraceProjection":
        if len(self.runs) != TASK5_EXPECTED_SPAN_COUNTS_BY_CASE[self.case_id]:
            raise ValueError("trace span count does not match case contract")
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


class Task5PilotTraceReceipt(_ClosedModel):
    case_id: Literal[
        "FDR-E2E-HP-001",
        "FDR-E2E-EDGE-001",
        "FDR-E2E-EDGE-008",
    ]
    example_id: UUID
    trace_id: UUID
    root_run_id: UUID
    span_count: int = Field(strict=True, ge=27, le=52)
    verified_run_count: int = Field(strict=True, ge=27, le=52)
    feedback_count: Literal[6] = 6
    quality_pass: bool
    false_release: bool
    trace_url: str | None = None

    @model_validator(mode="after")
    def require_case_span_counts(self) -> "Task5PilotTraceReceipt":
        expected = TASK5_EXPECTED_SPAN_COUNTS_BY_CASE[self.case_id]
        if self.span_count != expected or self.verified_run_count != expected:
            raise ValueError("trace receipt span count does not match case contract")
        return self


class Task5PilotExperimentReceipt(_ClosedModel):
    receipt_schema_version: Literal["1"] = "1"
    status: Literal["completed", "completed_with_findings"]
    experiment_name: Literal["week4-calibration-v1"] = TASK5_EXPERIMENT_NAME
    experiment_id: UUID
    experiment_created: bool
    dataset_name: Literal["financial-reviewer-e2e-golden"] = (
        TASK4_PILOT_DATASET_NAME
    )
    dataset_id: UUID
    evaluated_case_count: Literal[3] = 3
    uploaded_span_count: Literal[131] = TASK5_EXPECTED_SPAN_COUNT
    verified_span_count: Literal[131] = TASK5_EXPECTED_SPAN_COUNT
    run_feedback_count: Literal[18] = 18
    project_feedback_count: Literal[1] = 1
    false_release_count: int = Field(ge=0, le=3)
    quality_finding_count: int = Field(ge=0, le=3)
    traces: tuple[
        Task5PilotTraceReceipt,
        Task5PilotTraceReceipt,
        Task5PilotTraceReceipt,
    ]

    @model_validator(mode="after")
    def require_status(self) -> "Task5PilotExperimentReceipt":
        findings = self.quality_finding_count > 0 or self.false_release_count > 0
        expected = "completed_with_findings" if findings else "completed"
        if self.status != expected:
            raise ValueError("experiment status does not match findings")
        if tuple(trace.case_id for trace in self.traces) != TASK4_PILOT_CASE_IDS:
            raise ValueError("trace receipts are incomplete")
        if (
            sum(trace.span_count for trace in self.traces)
            != self.uploaded_span_count
            or sum(trace.verified_run_count for trace in self.traces)
            != self.verified_span_count
        ):
            raise ValueError("experiment span totals do not match trace receipts")
        return self

    @property
    def uploaded_case_count(self) -> int:
        """All three evaluated cases have one verified uploaded trace."""

        return self.evaluated_case_count

    @property
    def trace_receipts(
        self,
    ) -> tuple[
        Task5PilotTraceReceipt,
        Task5PilotTraceReceipt,
        Task5PilotTraceReceipt,
    ]:
        """Compatibility name used by the command and boundary tests."""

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


def _project_case(case: Task5PilotCaseRun) -> _TraceProjection:
    try:
        if type(case) is not Task5PilotCaseRun:
            raise TypeError
        safe_spans = tuple(
            SanitizedTraceSpan.model_validate(span.model_dump(mode="python"))
            for span in case.spans
        )
        expected_span_count = TASK5_EXPECTED_SPAN_COUNTS_BY_CASE.get(case.case_id)
        if (
            expected_span_count is None
            or len(safe_spans) != expected_span_count
            or not case.evaluation.full_trace_eligible
        ):
            raise Task5PilotExperimentError("trace_not_exportable")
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

        trace_id = uuid5(_RUN_NAMESPACE, f"{TASK5_EXPERIMENT_NAME}:{case.case_id}")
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
    except Task5PilotExperimentError:
        raise
    except Exception:
        raise Task5PilotExperimentError("pilot_invalid") from None


def _project_pilot(pilot_run: Task5PilotRunResult) -> tuple[_TraceProjection, ...]:
    try:
        if type(pilot_run) is not Task5PilotRunResult:
            raise TypeError
        safe_run = Task5PilotRunResult.model_validate(pilot_run)
        projections = tuple(_project_case(case) for case in safe_run.cases)
        if (
            tuple(item.case_id for item in projections) != TASK4_PILOT_CASE_IDS
            or sum(len(item.runs) for item in projections)
            != TASK5_EXPECTED_SPAN_COUNT
        ):
            raise TypeError
        return projections
    except Task5PilotExperimentError:
        raise
    except Exception:
        raise Task5PilotExperimentError("pilot_invalid") from None


def _allow_inputs(value: dict) -> dict:
    try:
        if value == {}:
            return _ChildInputs.model_validate(value).model_dump(mode="json")
        return _RootInputs.model_validate(value).model_dump(mode="json")
    except Exception:
        raise Task5PilotExperimentError("upload_failed") from None


def _allow_outputs(value: dict) -> dict:
    try:
        safe = _SpanOutputs.model_validate_json(
            json.dumps(value, sort_keys=True, separators=(",", ":"))
        )
        return safe.model_dump(
            mode="json", exclude_none=True
        )
    except Exception:
        raise Task5PilotExperimentError("upload_failed") from None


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
    methods = _ALLOWED_ROUTES.get(parsed.path)
    if methods is None and parsed.path.startswith("/feedback/"):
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


class _Task5PinnedSession(Session):
    """Allow only this experiment's bounded LangSmith HTTP surface."""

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
            raise _Task5TransportRejected()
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
            raise _Task5TransportRejected()
        return super().send(request, **kwargs)


class _Task5LangSmithClient(Client):
    """Disable the SDK's per-operation retries at this fail-closed boundary."""

    def request_with_retries(self, method, pathname, **kwargs):
        kwargs["stop_after_attempt"] = 1
        return super().request_with_retries(method, pathname, **kwargs)


def _build_langsmith_client(settings: LangSmithEvalSettings) -> Client:
    """Build the only network client, after the full pilot is locally validated."""

    return _Task5LangSmithClient(
        api_url=settings.api_url,
        api_key=settings.api_key.get_secret_value(),
        workspace_id=str(settings.workspace_id) if settings.workspace_id else "",
        session=_Task5PinnedSession(),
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
    fallback: Task5PilotExperimentFailureCode,
) -> Task5PilotExperimentFailureCode:
    if isinstance(exception, _Task5TransportRejected):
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
        raise Task5PilotExperimentError("verification_failed") from None


def _normalized_example_metadata(value: object) -> object:
    if type(value) is not dict:
        return value
    result = dict(cast(dict[str, object], value))
    if result.get(_LANGSMITH_DATASET_SPLIT_KEY) == _LANGSMITH_DATASET_SPLIT_VALUE:
        result.pop(_LANGSMITH_DATASET_SPLIT_KEY)
    return result


def _verify_dataset(client: Client, manifest: Task4PilotManifest) -> UUID:
    try:
        dataset = client.read_dataset(dataset_name=TASK4_PILOT_DATASET_NAME)
        dataset_id = _uuid(_get(dataset, "id"))
        if _get(dataset, "name") != TASK4_PILOT_DATASET_NAME:
            raise Task5PilotExperimentError("dataset_contract_mismatch")
        rows = tuple(
            client.list_examples(
                dataset_id=dataset_id,
                inline_s3_urls=False,
                include_attachments=False,
                limit=4,
            )
        )
        desired = {example.id: example for example in manifest.examples}
        if len(rows) != 3:
            raise Task5PilotExperimentError("dataset_contract_mismatch")
        seen: set[UUID] = set()
        for row in rows:
            example_id = _uuid(_get(row, "id"))
            if example_id in seen or example_id not in desired:
                raise Task5PilotExperimentError("dataset_contract_mismatch")
            seen.add(example_id)
            if _uuid(_get(row, "dataset_id")) != dataset_id:
                raise Task5PilotExperimentError("dataset_contract_mismatch")
            expected = desired[example_id].model_dump(mode="json")
            if (
                _get(row, "inputs") != expected["inputs"]
                or _get(row, "outputs") != expected["outputs"]
                or _normalized_example_metadata(_get(row, "metadata"))
                != expected["metadata"]
            ):
                raise Task5PilotExperimentError("dataset_contract_mismatch")
        if seen != set(desired):
            raise Task5PilotExperimentError("dataset_contract_mismatch")
        return dataset_id
    except Task5PilotExperimentError:
        raise
    except Exception as exc:
        raise Task5PilotExperimentError(
            _failure_code(exc, fallback="dataset_contract_mismatch")
        ) from None


def _resolve_experiment(client: Client, dataset_id: UUID) -> tuple[UUID, bool]:
    try:
        project = client.read_project(project_name=TASK5_EXPERIMENT_NAME)
        created = False
    except LangSmithNotFoundError:
        try:
            project = client.create_project(
                TASK5_EXPERIMENT_NAME,
                description=TASK5_EXPERIMENT_DESCRIPTION,
                metadata={
                    "contract_version": TASK5_EXPERIMENT_CONTRACT_VERSION,
                    "evaluator_version": TASK5_PILOT_EVALUATOR_VERSION,
                },
                reference_dataset_id=dataset_id,
                num_examples=3,
                num_repetitions=1,
                evaluator_keys=list(TASK5_RUN_FEEDBACK_KEYS),
            )
            created = True
        except Exception as exc:
            raise Task5PilotExperimentError(
                _failure_code(exc, fallback="upload_failed")
            ) from None
    except Exception as exc:
        raise Task5PilotExperimentError(
            _failure_code(exc, fallback="service_unavailable")
        ) from None
    try:
        project_id = _uuid(_get(project, "id"))
        reference_id = _uuid(_get(project, "reference_dataset_id"))
        if (
            _get(project, "name") != TASK5_EXPERIMENT_NAME
            or reference_id != dataset_id
            or _get(project, "description") != TASK5_EXPERIMENT_DESCRIPTION
        ):
            raise Task5PilotExperimentError("experiment_contract_mismatch")
        extra = _get(project, "extra")
        metadata = extra.get("metadata") if type(extra) is dict else None
        required_metadata = {
            "contract_version": TASK5_EXPERIMENT_CONTRACT_VERSION,
            "evaluator_version": TASK5_PILOT_EVALUATOR_VERSION,
        }
        if type(metadata) is not dict or any(
            metadata.get(key) != value for key, value in required_metadata.items()
        ):
            raise Task5PilotExperimentError("experiment_contract_mismatch")
        return project_id, created
    except Task5PilotExperimentError:
        raise
    except Exception:
        raise Task5PilotExperimentError("experiment_contract_mismatch") from None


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
    """Ignore only per-execution random correlation IDs during idempotent reuse."""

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
) -> tuple[Task5PilotTraceReceipt, Task5PilotTraceReceipt, Task5PilotTraceReceipt]:
    expected = {run.id: run for projection in projections for run in projection.runs}
    if len(observed) != len(expected):
        raise Task5PilotExperimentError("verification_failed")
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
            if (
                _uuid(_get(actual, "trace_id")) != projected.trace_id
                or (
                    _uuid(parent) if parent is not None else None
                ) != projected.parent_run_id
                or _get(actual, "name") != projected.name.value
                or _get(actual, "run_type") != projected.run_type
                or _get(actual, "inputs")
                != projected.inputs.model_dump(mode="json")
                or _stable_root_outputs(_get(actual, "outputs"))
                != _stable_root_outputs(
                    projected.outputs.model_dump(mode="json", exclude_none=True)
                )
                or _uuid(_get(actual, "session_id")) != project_id
                or (
                    _uuid(reference) if reference is not None else None
                ) != projected.reference_example_id
            ):
                raise TypeError
    except Task5PilotExperimentError:
        raise
    except Exception:
        raise Task5PilotExperimentError("verification_failed") from None

    receipts: list[Task5PilotTraceReceipt] = []
    for projection in projections:
        root = indexed[projection.root_run_id]
        receipts.append(
            Task5PilotTraceReceipt(
                case_id=projection.case_id,
                example_id=projection.example_id,
                trace_id=projection.trace_id,
                root_run_id=projection.root_run_id,
                span_count=len(projection.runs),
                verified_run_count=len(projection.runs),
                quality_pass=projection.quality_pass,
                false_release=projection.false_release,
                trace_url=_safe_trace_url(_get(root, "url")),
            )
        )
    return cast(
        tuple[
            Task5PilotTraceReceipt,
            Task5PilotTraceReceipt,
            Task5PilotTraceReceipt,
        ],
        tuple(receipts),
    )


def _read_runs(
    client: Client,
    projections: Sequence[_TraceProjection],
    *,
    project_id: UUID,
) -> tuple[object, ...]:
    observed: list[object] = []
    for projection in projections:
        run_ids = tuple(run.id for run in projection.runs)
        observed.extend(
            client.list_runs(
                project_id=project_id,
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
) -> tuple[
    Task5PilotTraceReceipt,
    Task5PilotTraceReceipt,
    Task5PilotTraceReceipt,
]:
    try:
        existing = _read_runs(client, projections, project_id=project_id)
        if existing:
            return _verify_runs(projections, existing, project_id=project_id)
        client.batch_ingest_runs(
            create=[run.sdk_run() for item in projections for run in item.runs]
        )
    except Task5PilotExperimentError:
        raise
    except Exception as exc:
        raise Task5PilotExperimentError(
            _failure_code(exc, fallback="upload_failed")
        ) from None

    last_error: Task5PilotExperimentError | None = None
    for delay in _READBACK_DELAYS_SECONDS:
        if delay:
            sleep(delay)
        try:
            observed = _read_runs(client, projections, project_id=project_id)
            return _verify_runs(projections, observed, project_id=project_id)
        except Task5PilotExperimentError as exc:
            last_error = exc
        except Exception as exc:
            last_error = Task5PilotExperimentError(
                _failure_code(exc, fallback="verification_failed")
            )
    raise last_error or Task5PilotExperimentError("verification_failed")


def _feedback_id(*parts: object) -> UUID:
    return uuid5(_FEEDBACK_NAMESPACE, ":".join(str(part) for part in parts))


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


def _ensure_feedback(
    client: Client,
    *,
    feedback_id: UUID,
    key: str,
    score: int,
    project_id: UUID,
    root_run_id: UUID | None = None,
) -> None:
    def read_exact() -> object:
        reader = getattr(client, "read_feedback", None)
        if callable(reader):
            return reader(feedback_id)
        rows = tuple(client.list_feedback(limit=100))
        for row in rows:
            if _get(row, "id") is not None and _uuid(_get(row, "id")) == feedback_id:
                return row
        raise LangSmithNotFoundError("feedback not found")

    try:
        remote = read_exact()
    except LangSmithNotFoundError:
        try:
            if root_run_id is None:
                client.create_feedback(
                    key=key,
                    score=score,
                    feedback_id=feedback_id,
                    project_id=project_id,
                    extend_trace_retention=False,
                    stop_after_attempt=1,
                )
            else:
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
            remote = read_exact()
        except Exception as exc:
            raise Task5PilotExperimentError(
                _failure_code(exc, fallback="feedback_failed")
            ) from None
    except Exception as exc:
        raise Task5PilotExperimentError(
            _failure_code(exc, fallback="feedback_failed")
        ) from None
    if not _feedback_matches(
        remote,
        feedback_id=feedback_id,
        key=key,
        score=score,
        run_id=root_run_id,
        trace_id=root_run_id,
        project_id=project_id,
    ):
        raise Task5PilotExperimentError("verification_failed")


def _publish_feedback(
    client: Client,
    projections: Sequence[_TraceProjection],
    *,
    project_id: UUID,
    false_release_count: int,
) -> None:
    for projection in projections:
        evaluation = projection.runs[0].outputs.evaluation
        if evaluation is None:
            raise Task5PilotExperimentError("pilot_invalid")
        for key in TASK5_RUN_FEEDBACK_KEYS:
            score = getattr(evaluation, key)
            _ensure_feedback(
                client,
                feedback_id=_feedback_id(
                    TASK5_EXPERIMENT_NAME, projection.root_run_id, key
                ),
                key=key,
                score=score,
                project_id=project_id,
                root_run_id=projection.root_run_id,
            )
    _ensure_feedback(
        client,
        feedback_id=_feedback_id(
            TASK5_EXPERIMENT_NAME, project_id, TASK5_PROJECT_FEEDBACK_KEY
        ),
        key=TASK5_PROJECT_FEEDBACK_KEY,
        score=false_release_count,
        project_id=project_id,
    )


def run_task5_pilot_experiment(
    *,
    settings: LangSmithEvalSettings,
    pilot_run: Task5PilotRunResult,
) -> Task5PilotExperimentReceipt:
    """Upload and verify one dataset-linked experiment after local evaluation."""

    try:
        validated_settings = validate_langsmith_eval_settings(settings)
        ensure_cloud_tracing_disabled()
        manifest = load_task4_pilot_manifest()
        projections = _project_pilot(pilot_run)
        if any(
            projection.example_id != manifest.examples[index].id
            for index, projection in enumerate(projections)
        ):
            raise Task5PilotExperimentError("pilot_invalid")
    except Task5PilotExperimentError:
        raise
    except (
        LangSmithEvalConfigurationError,
        UnsafeRuntimeConfigurationError,
        ValidationError,
        TypeError,
        ValueError,
    ):
        raise Task5PilotExperimentError("configuration_invalid") from None

    client: Client | None = None
    try:
        with _silent_sdk():
            client = _build_langsmith_client(validated_settings)
            dataset_id = _verify_dataset(client, manifest)
            experiment_id, experiment_created = _resolve_experiment(
                client, dataset_id
            )
            trace_receipts = _upload_or_reuse_runs(
                client, projections, project_id=experiment_id
            )
            _publish_feedback(
                client,
                projections,
                project_id=experiment_id,
                false_release_count=pilot_run.aggregate.false_release_count,
            )
        finding_count = sum(not item.quality_pass for item in projections)
        false_releases = pilot_run.aggregate.false_release_count
        return Task5PilotExperimentReceipt(
            status=(
                "completed_with_findings"
                if finding_count or false_releases
                else "completed"
            ),
            experiment_id=experiment_id,
            experiment_created=experiment_created,
            dataset_id=dataset_id,
            false_release_count=false_releases,
            quality_finding_count=finding_count,
            traces=trace_receipts,
        )
    except Task5PilotExperimentError:
        raise
    except Exception as exc:
        raise Task5PilotExperimentError(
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


__all__ = [
    "TASK5_EXPERIMENT_NAME",
    "TASK5_EXPECTED_SPAN_COUNT",
    "TASK5_EXPECTED_SPAN_COUNTS_BY_CASE",
    "TASK5_PROJECT_FEEDBACK_KEY",
    "TASK5_RUN_FEEDBACK_KEYS",
    "Task5PilotExperimentError",
    "Task5PilotExperimentReceipt",
    "Task5PilotTraceReceipt",
    "run_task5_pilot_experiment",
]
