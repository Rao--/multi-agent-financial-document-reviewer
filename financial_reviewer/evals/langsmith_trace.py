"""Project one complete sanitized local trace into a LangSmith run tree.

The financial reviewer runs before this module performs any network I/O. Only
closed enums, bounded counters, timings, random trace IDs, and the fixed Task 2
case ID can pass through the outbound models below.
"""

from __future__ import annotations

import io
import logging
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from threading import RLock
from time import sleep
from typing import Final, Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4, uuid5

from langsmith import Client
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from requests import Session
from urllib3.util import Retry

from financial_reviewer.evals.case_loader import (
    TASK2_CASE_ID,
    _is_task2_export_permit,
)
from financial_reviewer.evals.langsmith_runtime import (
    LangSmithEvalConfigurationError,
    LangSmithEvalSettings,
    validate_langsmith_eval_settings,
)
from financial_reviewer.evals.trace_evaluation import (
    TASK2_MAX_ADMITTED_DEPTH,
    Task2PreUploadQualityResult,
    TraceAdmissionReasonCode,
    TraceAdmissionRecord,
    build_task2_pre_upload_quality_result,
)
from financial_reviewer.foundation.config import (
    SYNTHETIC_EVALUATION_LANGSMITH_PROJECT,
    UnsafeRuntimeConfigurationError,
    ensure_cloud_tracing_disabled,
)
from financial_reviewer.local.telemetry import (
    ReviewTraceExportError,
    SafeDocumentType,
    SafeTraceDecisionAction,
    SafeTraceToolName,
    SanitizedTraceCause,
    SanitizedTraceDetails,
    SanitizedTraceSpan,
    TelemetryReasonCode,
    TraceCauseKind,
    TraceOperationKind,
    TraceSpanOutcome,
    TraceStage,
    operation_kind_for_stage,
)
from financial_reviewer.agents.agent2_verification import (
    MAX_INVALID_DECISIONS,
    MAX_VERIFICATION_MODEL_DECISIONS,
    MAX_VERIFICATION_TOOL_CALLS,
    VerificationFailureCode,
    VerificationStatus,
)
from financial_reviewer.agents.agent3_critic import (
    MAX_CRITIC_MODEL_ATTEMPTS,
    MAX_CRITIC_REPAIR_ATTEMPTS,
    CriticDisposition,
    CriticFailureCode,
    CriticReasonCode,
    CriticStatus,
)
from financial_reviewer.foundation.handoffs import (
    CriticHandoffFailureCode,
    VerificationHandoffFailureCode,
)
from financial_reviewer.foundation.schemas import (
    DocumentType,
    FailureCode,
    WorkflowStatus,
)
from financial_reviewer.orchestration.income_review import (
    IncomeReviewFailureCode,
    IncomeReviewOutcome,
    IncomeReviewReasonCode,
)


TASK2_EXPECTED_SPAN_COUNT: Final[int] = 31
TASK2_AGENT2_FAILURE_SPAN_COUNT: Final[int] = 29
TASK3_EXPECTED_SPAN_COUNT: Final[int] = 52
TASK3_AGENT2_FAILURE_SPAN_COUNT: Final[int] = 42
TASK3_CRITIC_REPAIR_SPAN_COUNT: Final[int] = 53
TASK3_MAX_SPAN_COUNT: Final[int] = 58
_CLIENT_TIMEOUT_MS: Final[tuple[int, int]] = (5_000, 15_000)
_MAX_BATCH_SIZE_BYTES: Final[int] = 8_000_000
_CHAIN_RUN_TYPE: Final[str] = "chain"
_DOTTED_ORDER_SEGMENT_PATTERN: Final[str] = (
    r"\d{8}T\d{12}Z[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
    r"[0-9a-f]{4}-[0-9a-f]{12}"
)
_DOTTED_ORDER_SEGMENT_LENGTH: Final[int] = 58
_MAX_DOTTED_ORDER_LENGTH: Final[int] = (
    _DOTTED_ORDER_SEGMENT_LENGTH
    + (TASK2_MAX_ADMITTED_DEPTH - 1) * (_DOTTED_ORDER_SEGMENT_LENGTH + 1)
)
# LangSmith indexes the batch and its derived ancestor token totals
# asynchronously. Poll only the read side; never repeat the review or upload.
_READBACK_DELAYS_SECONDS: Final[tuple[float, ...]] = (
    0.0,
    0.5,
    1.5,
    3.0,
    5.0,
)
_TASK2_API_PATHS: Final[frozenset[str]] = frozenset(
    {"/runs/batch", "/runs/query"}
)

Task2TraceFailureCode = Literal[
    "case_not_allowed",
    "configuration_invalid",
    "trace_invalid",
    "upload_failed",
    "verification_failed",
]
Task2TraceProfile = Literal[
    "released_30",
    "agent2_invalid_decision_28",
    "released_deep",
    "agent2_invalid_decision_deep",
]

_AGENT_2_DEEP_STAGES: Final[frozenset[TraceStage]] = frozenset(
    {
        TraceStage.AGENT_2_REQUEST_VALIDATION,
        TraceStage.AGENT_2_MODEL_DECISION,
        TraceStage.AGENT_2_MODEL_CALL,
        TraceStage.AGENT_2_DECISION_GUARD,
        TraceStage.AGENT_2_EXECUTE_TOOL,
        TraceStage.AGENT_2_TOOL_CALL,
        TraceStage.AGENT_2_FINALIZE,
    }
)
_AGENT_3_DEEP_STAGES: Final[frozenset[TraceStage]] = frozenset(
    {
        TraceStage.AGENT_3_MODEL_INITIAL,
        TraceStage.AGENT_3_MODEL_REPAIR,
    }
)
_DEEP_STAGES: Final[frozenset[TraceStage]] = (
    _AGENT_2_DEEP_STAGES | _AGENT_3_DEEP_STAGES
)
_MODEL_RUN_STAGES: Final[frozenset[TraceStage]] = frozenset(
    stage
    for stage in TraceStage
    if operation_kind_for_stage(stage) is TraceOperationKind.MODEL
)
_TOOL_RUN_STAGES: Final[frozenset[TraceStage]] = frozenset(
    stage
    for stage in TraceStage
    if operation_kind_for_stage(stage) is TraceOperationKind.TOOL
)
_INVALID_MODEL_REASONS: Final[frozenset[TelemetryReasonCode]] = frozenset(
    {
        "invalid_model_context",
        "malformed_model_json",
        "duplicate_model_json_key",
        "model_schema_violation",
        "invalid_model_output",
    }
)

_EXPECTED_STAGE_COUNTS: Final[Counter[TraceStage]] = Counter(
    {
        TraceStage.FINANCIAL_REVIEW: 1,
        TraceStage.INCOME_REVIEW_INPUT_VALIDATION: 1,
        TraceStage.EXTRACT_DOCUMENTS: 1,
        TraceStage.CROSS_DOCUMENT_IDENTITY_GATE: 1,
        TraceStage.VERIFICATION_INPUT_ASSEMBLE: 1,
        TraceStage.AGENT_2_VERIFICATION: 1,
        TraceStage.CRITIC_INPUT_ASSEMBLE: 1,
        TraceStage.AGENT_3_CRITIC: 1,
        TraceStage.FINAL_GATE: 1,
        TraceStage.RUNTIME_PREFLIGHT: 2,
        TraceStage.INPUT_VALIDATION: 2,
        TraceStage.DOCUMENT_STORAGE: 2,
        TraceStage.TELEMETRY_POLICY: 2,
        TraceStage.AGENT_1_EXTRACTION: 2,
        TraceStage.CLASSIFICATION: 2,
        TraceStage.DETERMINISTIC_EXTRACTION: 2,
        TraceStage.SCHEMA_VALIDATION: 2,
        TraceStage.EVIDENCE_GUARD: 2,
        TraceStage.AGENT_1_FINALIZE: 2,
        TraceStage.FINAL_REVIEW_DECISION: 2,
    }
)
_ROOT_CHILD_STAGES: Final[Counter[TraceStage]] = Counter(
    {
        TraceStage.INCOME_REVIEW_INPUT_VALIDATION: 1,
        TraceStage.EXTRACT_DOCUMENTS: 1,
        TraceStage.CROSS_DOCUMENT_IDENTITY_GATE: 1,
        TraceStage.VERIFICATION_INPUT_ASSEMBLE: 1,
        TraceStage.AGENT_2_VERIFICATION: 1,
        TraceStage.CRITIC_INPUT_ASSEMBLE: 1,
        TraceStage.AGENT_3_CRITIC: 1,
        TraceStage.FINAL_GATE: 1,
    }
)


def _without_critic_stages(
    counts: Counter[TraceStage],
) -> Counter[TraceStage]:
    failure_counts = counts.copy()
    del failure_counts[TraceStage.CRITIC_INPUT_ASSEMBLE]
    del failure_counts[TraceStage.AGENT_3_CRITIC]
    return failure_counts


_EXPECTED_AGENT2_FAILURE_STAGE_COUNTS: Final = _without_critic_stages(
    _EXPECTED_STAGE_COUNTS
)
_AGENT2_FAILURE_ROOT_CHILD_STAGES: Final = _without_critic_stages(
    _ROOT_CHILD_STAGES
)
_EXTRACT_CHILD_STAGES: Final[Counter[TraceStage]] = Counter(
    {
        TraceStage.RUNTIME_PREFLIGHT: 2,
        TraceStage.INPUT_VALIDATION: 2,
        TraceStage.DOCUMENT_STORAGE: 2,
        TraceStage.TELEMETRY_POLICY: 2,
        TraceStage.AGENT_1_EXTRACTION: 2,
        TraceStage.FINAL_REVIEW_DECISION: 2,
    }
)
_AGENT_1_CHILD_STAGES: Final[Counter[TraceStage]] = Counter(
    {
        TraceStage.CLASSIFICATION: 1,
        TraceStage.DETERMINISTIC_EXTRACTION: 1,
        TraceStage.SCHEMA_VALIDATION: 1,
        TraceStage.EVIDENCE_GUARD: 1,
        TraceStage.AGENT_1_FINALIZE: 1,
    }
)


def _expected_happy_span_facts() -> Counter[tuple[TraceStage, TraceSpanOutcome, object]]:
    facts: Counter[tuple[TraceStage, TraceSpanOutcome, object]] = Counter(
        {
            (TraceStage.FINANCIAL_REVIEW, TraceSpanOutcome.SUCCEEDED, None): 1,
            (
                TraceStage.INCOME_REVIEW_INPUT_VALIDATION,
                TraceSpanOutcome.ACCEPTED,
                None,
            ): 1,
            (TraceStage.EXTRACT_DOCUMENTS, TraceSpanOutcome.SUCCEEDED, None): 1,
            (
                TraceStage.CROSS_DOCUMENT_IDENTITY_GATE,
                TraceSpanOutcome.SUCCEEDED,
                None,
            ): 1,
            (
                TraceStage.VERIFICATION_INPUT_ASSEMBLE,
                TraceSpanOutcome.SUCCEEDED,
                None,
            ): 1,
            (TraceStage.AGENT_2_VERIFICATION, TraceSpanOutcome.SUCCEEDED, None): 1,
            (
                TraceStage.CRITIC_INPUT_ASSEMBLE,
                TraceSpanOutcome.SUCCEEDED,
                None,
            ): 1,
            (TraceStage.AGENT_3_CRITIC, TraceSpanOutcome.SUCCEEDED, None): 1,
            (TraceStage.FINAL_GATE, TraceSpanOutcome.SUCCEEDED, None): 1,
            (TraceStage.RUNTIME_PREFLIGHT, TraceSpanOutcome.SUCCEEDED, None): 2,
            (TraceStage.INPUT_VALIDATION, TraceSpanOutcome.ACCEPTED, None): 2,
            (TraceStage.DOCUMENT_STORAGE, TraceSpanOutcome.SUCCEEDED, "unknown"): 2,
            (TraceStage.TELEMETRY_POLICY, TraceSpanOutcome.SUCCEEDED, None): 2,
        }
    )
    document_stages = (
        TraceStage.AGENT_1_EXTRACTION,
        TraceStage.CLASSIFICATION,
        TraceStage.DETERMINISTIC_EXTRACTION,
        TraceStage.SCHEMA_VALIDATION,
        TraceStage.EVIDENCE_GUARD,
        TraceStage.AGENT_1_FINALIZE,
        TraceStage.FINAL_REVIEW_DECISION,
    )
    for document_type in ("pay_stub", "tax_form"):
        for stage in document_stages:
            facts[(stage, TraceSpanOutcome.SUCCEEDED, document_type)] += 1
    return facts


_EXPECTED_HAPPY_SPAN_FACTS: Final = _expected_happy_span_facts()


def _expected_agent2_failure_span_facts() -> Counter[
    tuple[TraceStage, TraceSpanOutcome, object]
]:
    facts = _EXPECTED_HAPPY_SPAN_FACTS.copy()
    for fact in (
        (TraceStage.FINANCIAL_REVIEW, TraceSpanOutcome.SUCCEEDED, None),
        (TraceStage.AGENT_2_VERIFICATION, TraceSpanOutcome.SUCCEEDED, None),
        (TraceStage.CRITIC_INPUT_ASSEMBLE, TraceSpanOutcome.SUCCEEDED, None),
        (TraceStage.AGENT_3_CRITIC, TraceSpanOutcome.SUCCEEDED, None),
        (TraceStage.FINAL_GATE, TraceSpanOutcome.SUCCEEDED, None),
    ):
        del facts[fact]
    facts[(TraceStage.FINANCIAL_REVIEW, TraceSpanOutcome.HUMAN_REVIEW, None)] = 1
    facts[(TraceStage.AGENT_2_VERIFICATION, TraceSpanOutcome.FAILED, None)] = 1
    facts[(TraceStage.FINAL_GATE, TraceSpanOutcome.FAILED, None)] = 1
    return facts


_EXPECTED_AGENT2_FAILURE_SPAN_FACTS: Final = (
    _expected_agent2_failure_span_facts()
)
_AGENT2_FAILURE_CAUSES: Final[
    dict[
        TraceStage,
        tuple[tuple[TraceStage, TraceCauseKind, TelemetryReasonCode], ...],
    ]
] = {
    TraceStage.AGENT_2_VERIFICATION: (
        (
            TraceStage.AGENT_2_VERIFICATION,
            TraceCauseKind.TECHNICAL_FAILURE,
            "invalid_model_decision",
        ),
    ),
    TraceStage.FINAL_GATE: (
        (
            TraceStage.FINAL_GATE,
            TraceCauseKind.VALIDATION_FAILURE,
            "verification_failed",
        ),
    ),
    TraceStage.FINANCIAL_REVIEW: (
        (
            TraceStage.AGENT_2_VERIFICATION,
            TraceCauseKind.TECHNICAL_FAILURE,
            "invalid_model_decision",
        ),
        (
            TraceStage.FINAL_GATE,
            TraceCauseKind.VALIDATION_FAILURE,
            "verification_failed",
        ),
    ),
}


class Task2TraceError(RuntimeError):
    """A stable trace/export failure that never contains SDK or payload text."""

    def __init__(self, code: Task2TraceFailureCode) -> None:
        self.code = code
        super().__init__(code)


class _Task2TransportError(RuntimeError):
    """Reject an SDK request before it can leave the pinned API boundary."""

    def __init__(self) -> None:
        super().__init__("task2_transport_rejected_request")


def _is_task2_api_url(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except (TypeError, ValueError):
        return False
    return (
        parsed.scheme == "https"
        and parsed.hostname == "api.smith.langchain.com"
        and port is None
        and parsed.username is None
        and parsed.password is None
        and parsed.path in _TASK2_API_PATHS
        and not parsed.query
        and not parsed.fragment
    )


def _safe_body(value: object) -> bool:
    if isinstance(value, str):
        size = len(value.encode("utf-8"))
    elif isinstance(value, (bytes, bytearray)):
        size = len(value)
    else:
        return False
    return 0 < size <= _MAX_BATCH_SIZE_BYTES


class _Task2PinnedSession(Session):
    """Permit only bounded POSTs to the two Task 2 LangSmith endpoints."""

    def __init__(self) -> None:
        super().__init__()
        self.trust_env = False

    def request(self, method: str, url: str, **kwargs: object):
        if (
            method.upper() != "POST"
            or not _is_task2_api_url(url)
            or not _safe_body(kwargs.get("data"))
            or kwargs.get("json") is not None
            or kwargs.get("files") is not None
            or kwargs.get("params") not in (None, {})
        ):
            raise _Task2TransportError()
        kwargs["allow_redirects"] = False
        return super().request(method, url, **kwargs)

    def send(self, request, **kwargs: object):
        if (
            request.method != "POST"
            or not _is_task2_api_url(request.url)
            or not _safe_body(request.body)
            or kwargs.get("allow_redirects") is not False
            or kwargs.get("stream") is not False
            or kwargs.get("verify") is not True
            or kwargs.get("cert") is not None
            or bool(kwargs.get("proxies"))
            or kwargs.get("timeout") != (5.0, 15.0)
        ):
            raise _Task2TransportError()
        return super().send(request, **kwargs)


class _Task2LangSmithClient(Client):
    """Cap SDK application retries to one attempt per HTTP operation."""

    def request_with_retries(self, method, pathname, **kwargs):
        kwargs["stop_after_attempt"] = 1
        return super().request_with_retries(method, pathname, **kwargs)


class BufferedSanitizedTraceSink:
    """Retain revalidated semantic spans locally until the review is complete."""

    __slots__ = ("_lock", "_spans")

    def __init__(self) -> None:
        self._lock = RLock()
        self._spans: list[SanitizedTraceSpan] = []

    def emit_span(self, span: SanitizedTraceSpan) -> None:
        """Copy only the closed ``SanitizedTraceSpan`` contract into memory."""

        try:
            if type(span) is not SanitizedTraceSpan:
                raise TypeError
            validated = SanitizedTraceSpan.model_validate(
                span.model_dump(mode="python", warnings="none")
            )
        except Exception:
            raise ReviewTraceExportError("trace_span_invalid") from None
        with self._lock:
            self._spans.append(validated)

    @property
    def spans(self) -> tuple[SanitizedTraceSpan, ...]:
        """Return an immutable snapshot in local completion order."""

        with self._lock:
            return tuple(self._spans)


class _Task2RootInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    case_id: Literal["FDR-E2E-HP-001"]
    evaluation_attempt_id: UUID

    @field_validator("evaluation_attempt_id")
    @classmethod
    def require_random_attempt_id(cls, value: UUID) -> UUID:
        if value.version != 4:
            raise ValueError("evaluation attempt ID must be UUIDv4")
        return value


class _Task2ChildInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Task2AdmissionMarkerInputs(BaseModel):
    """A random correlation handle; deliberately contains no case identifier."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    evaluation_attempt_id: UUID

    @field_validator("evaluation_attempt_id")
    @classmethod
    def require_random_attempt_id(cls, value: UUID) -> UUID:
        if value.version != 4:
            raise ValueError("evaluation attempt ID must be UUIDv4")
        return value


class _Task2AdmissionMarkerOutputs(BaseModel):
    """The only cloud-visible facts about a rejected authorized trace."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    record_schema_version: Literal["1"] = "1"
    status: Literal["rejected"] = "rejected"
    reason_code: Literal[
        "privacy_violation",
        "schema_invalid",
        "hierarchy_invalid",
    ]


class _Task2AdmissionMarkerRun(BaseModel):
    """One standalone LangSmith run replacing an unsafe rejected trace payload."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: UUID
    trace_id: UUID
    dotted_order: str
    name: Literal["evaluation.trace_admission"] = "evaluation.trace_admission"
    run_type: Literal["chain"] = "chain"
    inputs: _Task2AdmissionMarkerInputs
    outputs: _Task2AdmissionMarkerOutputs
    start_time: datetime
    end_time: datetime
    session_name: Literal["financial-reviewer-week4-evals"] = (
        SYNTHETIC_EVALUATION_LANGSMITH_PROJECT
    )

    @model_validator(mode="after")
    def validate_marker(self) -> "_Task2AdmissionMarkerRun":
        if (
            self.id != self.trace_id
            or self.end_time != self.start_time
            or self.dotted_order != _timestamp_segment(self.start_time, self.id)
        ):
            raise ValueError("invalid trace admission marker")
        return self

    def sdk_run(self) -> dict[str, object]:
        validated = _Task2AdmissionMarkerRun.model_validate(
            self.model_dump(mode="python", warnings="none")
        )
        return validated.model_dump(mode="python", warnings="none")


class _ProjectedCause(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, use_enum_values=True)
    origin_stage: TraceStage
    kind: TraceCauseKind
    reason_code: TelemetryReasonCode


class _Task2ReviewSummary(BaseModel):
    """Explicitly selected, PII-free fields from ``IncomeReviewOutcome``."""

    model_config = ConfigDict(extra="forbid", frozen=True, use_enum_values=True)

    status: WorkflowStatus
    release_allowed: bool
    final_reason_code: IncomeReviewReasonCode
    document_types: tuple[DocumentType, ...]
    verification_status: VerificationStatus | None = None
    failure_code: IncomeReviewFailureCode | None = None
    upstream_failure_codes: tuple[FailureCode, ...] = Field(
        default=(),
        max_length=2,
    )
    handoff_failure_code: VerificationHandoffFailureCode | None = None
    verification_failure_code: VerificationFailureCode | None = None
    critic_handoff_failure_code: CriticHandoffFailureCode | None = None
    critic_status: CriticStatus | None = None
    critic_disposition: CriticDisposition | None = None
    critic_reason_code: CriticReasonCode | None = None
    critic_failure_code: CriticFailureCode | None = None
    tool_call_count: int = Field(ge=0, le=MAX_VERIFICATION_TOOL_CALLS)
    invalid_decision_count: int = Field(ge=0, le=MAX_INVALID_DECISIONS + 1)
    critic_attempt_count: int = Field(ge=0, le=MAX_CRITIC_MODEL_ATTEMPTS)
    critic_repair_count: int = Field(ge=0, le=MAX_CRITIC_REPAIR_ATTEMPTS)
    trace_span_count: int = Field(
        ge=1,
        le=TASK3_MAX_SPAN_COUNT,
    )
    hierarchy_valid: Literal[True] = True


def _profile_from_review(
    review: _Task2ReviewSummary,
    *,
    detailed: bool,
) -> Task2TraceProfile:
    common = (
        set(review.document_types)
        == {DocumentType.PAY_STUB, DocumentType.TAX_FORM}
        and review.hierarchy_valid is True
    )
    released = (
        common
        and review.status == WorkflowStatus.RELEASED
        and review.release_allowed is True
        and review.final_reason_code
        == IncomeReviewReasonCode.CONSISTENT_INCOME_GROUNDED
        and review.failure_code is None
        and not review.upstream_failure_codes
        and review.handoff_failure_code is None
        and review.verification_status == VerificationStatus.CONSISTENT
        and review.verification_failure_code is None
        and review.critic_handoff_failure_code is None
        and review.critic_status == CriticStatus.COMPLETED
        and review.critic_disposition == CriticDisposition.GROUNDED
        and review.critic_reason_code == CriticReasonCode.EVIDENCE_CONSISTENT
        and review.critic_failure_code is None
    )
    if released and not detailed and (
        review.tool_call_count == 3
        and review.invalid_decision_count == 0
        and review.critic_attempt_count == 1
        and review.critic_repair_count == 0
        and review.trace_span_count == TASK2_EXPECTED_SPAN_COUNT
    ):
        return "released_30"
    if released and detailed and (
        review.tool_call_count in {3, 4}
        and review.invalid_decision_count in {0, 1}
        and review.critic_attempt_count in {1, 2}
        and review.critic_repair_count == review.critic_attempt_count - 1
    ):
        return "released_deep"
    agent2_failure = (
        common
        and review.status == WorkflowStatus.HUMAN_REVIEW
        and review.release_allowed is False
        and review.final_reason_code == IncomeReviewReasonCode.PROCESSING_FAILURE
        and review.failure_code == IncomeReviewFailureCode.VERIFICATION_FAILED
        and not review.upstream_failure_codes
        and review.handoff_failure_code is None
        and review.verification_status == VerificationStatus.FAILED
        and review.verification_failure_code
        == VerificationFailureCode.INVALID_MODEL_DECISION
        and review.critic_handoff_failure_code is None
        and review.critic_status is None
        and review.critic_disposition is None
        and review.critic_reason_code is None
        and review.critic_failure_code is None
        and review.tool_call_count == 1
        and review.invalid_decision_count == 2
        and review.critic_attempt_count == 0
        and review.critic_repair_count == 0
    )
    if (
        agent2_failure
        and not detailed
        and review.trace_span_count == TASK2_AGENT2_FAILURE_SPAN_COUNT
    ):
        return "agent2_invalid_decision_28"
    if agent2_failure and detailed:
        return "agent2_invalid_decision_deep"
    raise ValueError("invalid Task 2 review profile")


def _span_count_for_profile(profile: Task2TraceProfile) -> int:
    if profile in {"released_30", "released_deep"}:
        return TASK2_EXPECTED_SPAN_COUNT
    return TASK2_AGENT2_FAILURE_SPAN_COUNT


def _stage_counts_for_profile(
    profile: Task2TraceProfile,
) -> Counter[TraceStage]:
    if profile in {"released_30", "released_deep"}:
        return _EXPECTED_STAGE_COUNTS
    return _EXPECTED_AGENT2_FAILURE_STAGE_COUNTS


def _root_children_for_profile(
    profile: Task2TraceProfile,
) -> Counter[TraceStage]:
    if profile in {"released_30", "released_deep"}:
        return _ROOT_CHILD_STAGES
    return _AGENT2_FAILURE_ROOT_CHILD_STAGES


def _span_facts_for_profile(
    profile: Task2TraceProfile,
) -> Counter[tuple[TraceStage, TraceSpanOutcome, object]]:
    if profile in {"released_30", "released_deep"}:
        return _EXPECTED_HAPPY_SPAN_FACTS
    return _EXPECTED_AGENT2_FAILURE_SPAN_FACTS


def _causes_for_profile(
    profile: Task2TraceProfile,
) -> dict[
    TraceStage,
    tuple[tuple[TraceStage, TraceCauseKind, TelemetryReasonCode], ...],
]:
    if profile in {"released_30", "released_deep"}:
        return {}
    return _AGENT2_FAILURE_CAUSES


def _is_detailed_profile(profile: Task2TraceProfile) -> bool:
    return profile in {"released_deep", "agent2_invalid_decision_deep"}


class _ProjectedDetails(BaseModel):
    """Safe operational dimensions copied from a sanitized local span."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        revalidate_instances="always",
    )

    attempt_number: int | None = Field(
        default=None,
        ge=1,
        le=MAX_VERIFICATION_MODEL_DECISIONS,
    )
    tool_call_number: int | None = Field(
        default=None,
        ge=1,
        le=MAX_VERIFICATION_TOOL_CALLS,
    )
    decision_action: SafeTraceDecisionAction | None = None
    tool_name: SafeTraceToolName | None = None
    retry_number: Literal[1] | None = None

    @model_validator(mode="after")
    def validate_nonempty(self) -> "_ProjectedDetails":
        if not self.model_dump(exclude_none=True):
            raise ValueError("projected trace details cannot be empty")
        if self.decision_action == "call_tool" and self.tool_name is None:
            raise ValueError("tool decisions require an allowlisted tool")
        if self.decision_action == "complete" and self.tool_name is not None:
            raise ValueError("complete decisions cannot name a tool")
        return self


class _ProjectedUsageMetadata(BaseModel):
    """Native LangSmith token counters; no model, prompt, output, or cost."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        revalidate_instances="always",
    )

    input_tokens: int = Field(ge=0, le=1_000_000)
    output_tokens: int = Field(ge=0, le=1_000_000)
    total_tokens: int = Field(ge=0, le=2_000_000)

    @model_validator(mode="after")
    def validate_total(self) -> "_ProjectedUsageMetadata":
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("projected token total is inconsistent")
        return self


class _ProjectedOutputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, use_enum_values=True)

    outcome: TraceSpanOutcome
    operation_kind: TraceOperationKind
    document_type: SafeDocumentType | None = None
    causes: tuple[_ProjectedCause, ...] = ()
    details: _ProjectedDetails | None = None
    usage_metadata: _ProjectedUsageMetadata | None = None
    review: _Task2ReviewSummary | None = None
    evaluation: Task2PreUploadQualityResult | None = None


def _run_type_for_stage(
    stage: TraceStage | str,
) -> Literal["chain", "llm", "tool"]:
    try:
        safe_stage = TraceStage(stage)
    except (TypeError, ValueError):
        raise _trace_error() from None
    operation_kind = operation_kind_for_stage(safe_stage)
    if operation_kind is TraceOperationKind.MODEL:
        return "llm"
    if operation_kind is TraceOperationKind.TOOL:
        return "tool"
    return "chain"


def _source_details_from_outputs(
    outputs: _ProjectedOutputs,
) -> SanitizedTraceDetails | None:
    values = (
        outputs.details.model_dump(mode="python", exclude_none=True)
        if outputs.details is not None
        else {}
    )
    if outputs.usage_metadata is not None:
        values.update(
            input_token_count=outputs.usage_metadata.input_tokens,
            output_token_count=outputs.usage_metadata.output_tokens,
        )
    if not values:
        return None
    return SanitizedTraceDetails.model_validate(values)


class _ProjectedRun(BaseModel):
    """Exact SDK create record; arbitrary metadata has no representable field."""

    model_config = ConfigDict(extra="forbid", frozen=True, use_enum_values=True)

    id: UUID
    trace_id: UUID
    parent_run_id: UUID | None = None
    dotted_order: str = Field(
        pattern=(
            rf"^{_DOTTED_ORDER_SEGMENT_PATTERN}"
            rf"(?:\.{_DOTTED_ORDER_SEGMENT_PATTERN})"
            rf"{{0,{TASK2_MAX_ADMITTED_DEPTH - 1}}}$"
        ),
        min_length=_DOTTED_ORDER_SEGMENT_LENGTH,
        max_length=_MAX_DOTTED_ORDER_LENGTH,
    )
    name: TraceStage
    run_type: Literal["chain", "llm", "tool"] = _CHAIN_RUN_TYPE
    inputs: _Task2RootInputs | _Task2ChildInputs
    outputs: _ProjectedOutputs
    start_time: datetime
    end_time: datetime
    session_name: Literal["financial-reviewer-week4-evals"] = (
        SYNTHETIC_EVALUATION_LANGSMITH_PROJECT
    )

    @model_validator(mode="after")
    def validate_stage_projection(self) -> "_ProjectedRun":
        try:
            safe_stage = TraceStage(self.name)
            expected_operation_kind = operation_kind_for_stage(safe_stage)
            projected_operation_kind = TraceOperationKind(
                self.outputs.operation_kind
            )
        except (TypeError, ValueError):
            raise ValueError("invalid projected operation kind") from None
        if (
            self.run_type != _run_type_for_stage(safe_stage)
            or projected_operation_kind is not expected_operation_kind
        ):
            raise ValueError("invalid projected run type")
        if (
            self.outputs.usage_metadata is not None
            and safe_stage not in _MODEL_RUN_STAGES
        ):
            raise ValueError("token usage is allowed only on model-call spans")
        try:
            SanitizedTraceSpan(
                trace_id="0" * 32,
                span_id="1" * 16,
                stage=safe_stage,
                outcome=TraceSpanOutcome(self.outputs.outcome),
                started_at=self.start_time,
                ended_at=self.end_time,
                duration_ms=max(
                    0,
                    int((self.end_time - self.start_time).total_seconds() * 1_000),
                ),
                document_type=self.outputs.document_type,
                causes=tuple(
                    SanitizedTraceCause(
                        origin_stage=TraceStage(cause.origin_stage),
                        kind=TraceCauseKind(cause.kind),
                        reason_code=cause.reason_code,
                    )
                    for cause in self.outputs.causes
                ),
                details=_source_details_from_outputs(self.outputs),
            )
        except Exception:
            raise ValueError("invalid projected span details") from None
        return self


class Task2TraceProjection(BaseModel):
    """Fully validated parent-first payload prepared before egress begins."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_id: UUID
    root_run_id: UUID
    expected_profile: Task2TraceProfile | None = None
    runs: tuple[_ProjectedRun, ...] = Field(
        min_length=1,
        max_length=TASK3_MAX_SPAN_COUNT,
    )

    @model_validator(mode="after")
    def validate_projection_tree(self) -> "Task2TraceProjection":
        if self.root_run_id != self.trace_id:
            raise ValueError("invalid Task 2 projection")
        if any(run.trace_id != self.trace_id for run in self.runs):
            raise ValueError("invalid Task 2 projection")
        if not self.runs or self.runs[0].id != self.root_run_id:
            raise ValueError("invalid Task 2 projection")

        root_review = self.runs[0].outputs.review
        root_evaluation = self.runs[0].outputs.evaluation
        if (
            root_review is None
            or root_evaluation is None
            or root_review.trace_span_count != len(self.runs)
            or TraceStage(self.runs[0].name) is not TraceStage.FINANCIAL_REVIEW
        ):
            raise ValueError("invalid Task 2 projection")
        if len({run.id for run in self.runs}) != len(self.runs):
            raise ValueError("invalid Task 2 projection")

        by_id = {run.id: run for run in self.runs}
        seen: set[UUID] = set()
        roots = 0
        for index, run in enumerate(self.runs):
            if run.parent_run_id is None:
                roots += 1
                if index != 0:
                    raise ValueError("invalid Task 2 projection")
                if not isinstance(run.inputs, _Task2RootInputs):
                    raise ValueError("invalid Task 2 projection")
                if run.outputs.review is None or run.outputs.evaluation is None:
                    raise ValueError("invalid Task 2 projection")
                if run.dotted_order != _timestamp_segment(run.start_time, run.id):
                    raise ValueError("invalid Task 2 projection")
            else:
                parent = by_id.get(run.parent_run_id)
                if (
                    parent is None
                    or run.parent_run_id not in seen
                    or not isinstance(run.inputs, _Task2ChildInputs)
                    or run.outputs.review is not None
                    or run.outputs.evaluation is not None
                    or run.dotted_order
                    != (
                        f"{parent.dotted_order}."
                        f"{_timestamp_segment(run.start_time, run.id)}"
                    )
                    or run.start_time < parent.start_time
                    or run.end_time > parent.end_time
                ):
                    raise ValueError("invalid Task 2 projection")
            if run.end_time < run.start_time:
                raise ValueError("invalid Task 2 projection")
            seen.add(run.id)
        if roots != 1:
            raise ValueError("invalid Task 2 projection")
        if self.expected_profile is not None:
            try:
                detailed = any(run.name in _DEEP_STAGES for run in self.runs)
                if _profile_from_review(root_review, detailed=detailed) != (
                    self.expected_profile
                ):
                    raise ValueError
                _validate_projected_contract(
                    self.runs,
                    root_review,
                    self.expected_profile,
                )
            except (TypeError, ValueError, ValidationError, Task2TraceError):
                raise ValueError("invalid Task 2 projection") from None
        return self

    def sdk_runs(self) -> list[dict[str, object]]:
        """Return fresh exact dictionaries so SDK mutation cannot alter this model."""

        validated = Task2TraceProjection.model_validate(
            self.model_dump(mode="python", warnings="none")
        )
        return [
            run.model_dump(mode="python", exclude_none=True, warnings="none")
            for run in validated.runs
        ]


class Task2TraceReceipt(BaseModel):
    """Safe proof that the one trace was uploaded and read back."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    project_name: Literal["financial-reviewer-week4-evals"] = (
        SYNTHETIC_EVALUATION_LANGSMITH_PROJECT
    )
    trace_id: UUID
    root_run_id: UUID
    span_count: int = Field(
        ge=1,
        le=TASK3_MAX_SPAN_COUNT,
    )
    verified_run_count: int = Field(
        ge=1,
        le=TASK3_MAX_SPAN_COUNT,
    )
    trace_url: str | None = None

    @model_validator(mode="after")
    def validate_counts(self) -> "Task2TraceReceipt":
        if self.span_count != self.verified_run_count:
            raise ValueError("Task 2 receipt counts must match")
        return self


class Task2AdmissionMarkerReceipt(BaseModel):
    """Safe proof that one authorized admission rejection was recorded remotely."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    project_name: Literal["financial-reviewer-week4-evals"] = (
        SYNTHETIC_EVALUATION_LANGSMITH_PROJECT
    )
    admission_attempt_id: UUID
    trace_id: UUID
    verified_run_count: Literal[1] = 1
    reason_code: TraceAdmissionReasonCode
    trace_url: str | None = None

    @model_validator(mode="after")
    def reject_unauthorized_cloud_marker(self) -> "Task2AdmissionMarkerReceipt":
        if self.reason_code == "case_not_authorized":
            raise ValueError("unauthorized cases cannot have a cloud marker")
        return self


def _trace_error(code: Task2TraceFailureCode = "trace_invalid") -> Task2TraceError:
    return Task2TraceError(code)


def _revalidate_spans(
    spans: Sequence[SanitizedTraceSpan],
) -> tuple[SanitizedTraceSpan, ...]:
    try:
        if (
            not 1 <= len(spans) <= TASK3_MAX_SPAN_COUNT
            or any(type(span) is not SanitizedTraceSpan for span in spans)
        ):
            raise TypeError
        return tuple(
            SanitizedTraceSpan.model_validate(
                span.model_dump(mode="python", warnings="none")
            )
            for span in spans
        )
    except Exception:
        raise _trace_error() from None


def _structural_tree(
    spans: Sequence[SanitizedTraceSpan],
) -> tuple[
    tuple[SanitizedTraceSpan, ...],
    SanitizedTraceSpan,
    dict[str, list[SanitizedTraceSpan]],
]:
    """Revalidate one bounded connected tree without judging its behavior."""

    safe = _revalidate_spans(spans)
    if len({span.trace_id for span in safe}) != 1:
        raise _trace_error()
    by_id = {span.span_id: span for span in safe}
    if len(by_id) != len(safe):
        raise _trace_error()
    roots = [span for span in safe if span.parent_span_id is None]
    if len(roots) != 1 or roots[0].stage is not TraceStage.FINANCIAL_REVIEW:
        raise _trace_error()
    root = roots[0]

    children: dict[str, list[SanitizedTraceSpan]] = defaultdict(list)
    for span in safe:
        if span.parent_span_id is None:
            continue
        parent = by_id.get(span.parent_span_id)
        if parent is None:
            raise _trace_error()
        if span.started_at < parent.started_at or span.ended_at > parent.ended_at:
            raise _trace_error()
        children[parent.span_id].append(span)

    visited: set[str] = set()
    active: set[str] = set()

    def visit(span: SanitizedTraceSpan) -> None:
        if span.span_id in active or span.span_id in visited:
            raise _trace_error()
        active.add(span.span_id)
        for child in children.get(span.span_id, ()):
            visit(child)
        active.remove(span.span_id)
        visited.add(span.span_id)

    visit(root)
    if visited != set(by_id):
        raise _trace_error()
    return safe, root, children


def _validated_tree(
    spans: Sequence[SanitizedTraceSpan],
    *,
    profile: Task2TraceProfile,
    review: _Task2ReviewSummary,
) -> tuple[
    tuple[SanitizedTraceSpan, ...],
    SanitizedTraceSpan,
    dict[str, list[SanitizedTraceSpan]],
]:
    """Validate the legacy skeleton and any complete Task 3 child grammar."""

    safe, root, children = _structural_tree(spans)
    detailed = _is_detailed_profile(profile)
    base = tuple(span for span in safe if span.stage not in _DEEP_STAGES)
    expected_base_count = _span_count_for_profile(profile)
    if len(base) != expected_base_count or detailed != any(
        span.stage in _DEEP_STAGES for span in safe
    ):
        raise _trace_error()
    if not detailed and len(safe) != expected_base_count:
        raise _trace_error()
    if (
        Counter(span.stage for span in base)
        != _stage_counts_for_profile(profile)
        or Counter(
            (span.stage, span.outcome, span.document_type) for span in base
        )
        != _span_facts_for_profile(profile)
    ):
        raise _trace_error()
    expected_causes = _causes_for_profile(profile)
    for span in base:
        if detailed and span is root:
            continue
        actual_causes = tuple(
            (cause.origin_stage, cause.kind, cause.reason_code)
            for cause in span.causes
        )
        if actual_causes != expected_causes.get(span.stage, ()):
            raise _trace_error()

    if Counter(item.stage for item in children[root.span_id]) != (
        _root_children_for_profile(profile)
    ):
        raise _trace_error()
    extract = next(
        item
        for item in children[root.span_id]
        if item.stage is TraceStage.EXTRACT_DOCUMENTS
    )
    if Counter(item.stage for item in children[extract.span_id]) != _EXTRACT_CHILD_STAGES:
        raise _trace_error()
    agent_1_spans = [
        item
        for item in children[extract.span_id]
        if item.stage is TraceStage.AGENT_1_EXTRACTION
    ]
    if len(agent_1_spans) != 2 or any(
        Counter(item.stage for item in children[agent_1.span_id])
        != _AGENT_1_CHILD_STAGES
        for agent_1 in agent_1_spans
    ):
        raise _trace_error()
    if detailed:
        _validate_deep_trace(safe, root, children, profile, review)
    return safe, root, children


_PROVIDER_CALL_FIELDS = frozenset({"task_name", "model_id", "stop_reason"})


def _details(span: SanitizedTraceSpan) -> dict[str, object]:
    if span.details is None:
        return {}
    return span.details.model_dump(
        mode="python",
        exclude_none=True,
        exclude=_PROVIDER_CALL_FIELDS,
        warnings="none",
    )


def _decision_details(span: SanitizedTraceSpan) -> dict[str, object]:
    return {
        key: value
        for key, value in _details(span).items()
        if key not in {"input_token_count", "output_token_count"}
    }


def _cause_keys(
    span: SanitizedTraceSpan,
) -> tuple[tuple[TraceStage, TraceCauseKind, TelemetryReasonCode], ...]:
    return tuple(
        (cause.origin_stage, cause.kind, cause.reason_code)
        for cause in span.causes
    )


def _ordered_siblings(
    spans: Sequence[SanitizedTraceSpan],
) -> list[SanitizedTraceSpan]:
    ordered = sorted(spans, key=lambda span: (span.started_at, span.span_id))
    if any(
        previous.ended_at > current.started_at
        for previous, current in zip(ordered, ordered[1:])
    ):
        raise _trace_error()
    return ordered


def _single_child(
    children: dict[str, list[SanitizedTraceSpan]],
    parent: SanitizedTraceSpan,
    stage: TraceStage,
) -> SanitizedTraceSpan:
    nested = children.get(parent.span_id, ())
    if len(nested) != 1 or nested[0].stage is not stage:
        raise _trace_error()
    return nested[0]


def _validate_model_pair(
    node: SanitizedTraceSpan,
    call: SanitizedTraceSpan,
    guard: SanitizedTraceSpan,
    *,
    attempt: int,
    retry_expected: bool,
) -> None:
    if (
        node.outcome is not call.outcome
        or node.causes
        or node.document_type is not None
        or call.document_type is not None
        or guard.document_type is not None
        or _decision_details(node) != _decision_details(call)
        or _decision_details(node) != _decision_details(guard)
        or _details(node).get("attempt_number") != attempt
        or _details(call).get("attempt_number") != attempt
        or _details(guard).get("attempt_number") != attempt
    ):
        raise _trace_error()
    expected_retry = 1 if retry_expected else None
    if any(
        _details(span).get("retry_number") != expected_retry
        for span in (node, call, guard)
    ):
        raise _trace_error()
    action = _details(call).get("decision_action")
    if call.outcome is TraceSpanOutcome.SUCCEEDED:
        if action not in {"call_tool", "complete"} or call.causes:
            raise _trace_error()
    elif call.outcome is TraceSpanOutcome.REJECTED:
        if (
            action is not None
            or len(call.causes) != 1
            or call.causes[0].origin_stage is not TraceStage.AGENT_2_MODEL_CALL
            or call.causes[0].kind is not TraceCauseKind.VALIDATION_FAILURE
            or call.causes[0].reason_code not in _INVALID_MODEL_REASONS
        ):
            raise _trace_error()
    elif call.outcome is TraceSpanOutcome.FAILED:
        if action is not None or _cause_keys(call) != (
            (
                TraceStage.AGENT_2_MODEL_CALL,
                TraceCauseKind.TECHNICAL_FAILURE,
                "model_decision_failed",
            ),
        ):
            raise _trace_error()
    else:
        raise _trace_error()


def _validate_tool_pair(
    node: SanitizedTraceSpan,
    call: SanitizedTraceSpan,
    *,
    call_number: int,
    expected_tool: object,
) -> bool:
    node_details = _details(node)
    call_details = _details(call)
    if (
        node.document_type is not None
        or call.document_type is not None
        or node_details != call_details
        or node_details.get("tool_call_number") != call_number
        or node_details.get("tool_name") != expected_tool
        or node.causes
    ):
        raise _trace_error()
    if call.outcome is TraceSpanOutcome.SUCCEEDED:
        if call.causes or node.outcome not in {
            TraceSpanOutcome.SUCCEEDED,
            TraceSpanOutcome.BLOCKED,
        }:
            raise _trace_error()
        return node.outcome is TraceSpanOutcome.SUCCEEDED
    if call.outcome is TraceSpanOutcome.REJECTED:
        if (
            node.outcome is not TraceSpanOutcome.REJECTED
            or _cause_keys(call)
            != (
                (
                    TraceStage.AGENT_2_TOOL_CALL,
                    TraceCauseKind.VALIDATION_FAILURE,
                    "invalid_tool_arguments",
                ),
            )
        ):
            raise _trace_error()
        return False
    raise _trace_error()


def _validate_agent2_path(
    children: dict[str, list[SanitizedTraceSpan]],
    outer: SanitizedTraceSpan,
    profile: Task2TraceProfile,
    review: _Task2ReviewSummary,
) -> tuple[int, int]:
    direct = _ordered_siblings(children.get(outer.span_id, ()))
    allowed_direct = {
        TraceStage.AGENT_2_REQUEST_VALIDATION,
        TraceStage.AGENT_2_MODEL_DECISION,
        TraceStage.AGENT_2_DECISION_GUARD,
        TraceStage.AGENT_2_EXECUTE_TOOL,
        TraceStage.AGENT_2_FINALIZE,
    }
    if (
        len(direct) < 5
        or any(span.stage not in allowed_direct for span in direct)
        or direct[0].stage is not TraceStage.AGENT_2_REQUEST_VALIDATION
        or direct[-1].stage is not TraceStage.AGENT_2_FINALIZE
        or direct[0].outcome is not TraceSpanOutcome.ACCEPTED
        or direct[0].details is not None
        or direct[0].causes
        or children.get(direct[0].span_id)
        or direct[-1].details is not None
        or children.get(direct[-1].span_id)
    ):
        raise _trace_error()

    cursor = 1
    attempt = 0
    tool_call_count = 0
    invalid_count = 0
    retry_expected = False
    actions: list[tuple[object, object]] = []
    guards: list[SanitizedTraceSpan] = []
    successful_tools: list[object] = []
    while cursor < len(direct) - 1:
        node = direct[cursor]
        if node.stage is not TraceStage.AGENT_2_MODEL_DECISION:
            raise _trace_error()
        attempt += 1
        if attempt > MAX_VERIFICATION_MODEL_DECISIONS or cursor + 1 >= len(direct):
            raise _trace_error()
        call = _single_child(children, node, TraceStage.AGENT_2_MODEL_CALL)
        guard = direct[cursor + 1]
        if guard.stage is not TraceStage.AGENT_2_DECISION_GUARD or children.get(
            guard.span_id
        ):
            raise _trace_error()
        _validate_model_pair(
            node,
            call,
            guard,
            attempt=attempt,
            retry_expected=retry_expected,
        )
        retry_expected = False
        guards.append(guard)
        action = _details(node).get("decision_action")
        tool_name = _details(node).get("tool_name")
        actions.append((action, tool_name))
        cursor += 2

        if guard.outcome is TraceSpanOutcome.ACCEPTED:
            if guard.causes or node.outcome is not TraceSpanOutcome.SUCCEEDED:
                raise _trace_error()
            if action == "complete":
                if cursor != len(direct) - 1:
                    raise _trace_error()
                break
            if action != "call_tool" or cursor >= len(direct) - 1:
                raise _trace_error()
            execute = direct[cursor]
            if execute.stage is not TraceStage.AGENT_2_EXECUTE_TOOL:
                raise _trace_error()
            tool_call_count += 1
            if tool_call_count > MAX_VERIFICATION_TOOL_CALLS:
                raise _trace_error()
            tool_call = _single_child(children, execute, TraceStage.AGENT_2_TOOL_CALL)
            continued = _validate_tool_pair(
                execute,
                tool_call,
                call_number=tool_call_count,
                expected_tool=tool_name,
            )
            cursor += 1
            if tool_call.outcome is TraceSpanOutcome.REJECTED:
                invalid_count += 1
                retry_expected = True
            elif continued:
                successful_tools.append(tool_name)
            elif execute.outcome in {
                TraceSpanOutcome.BLOCKED,
                TraceSpanOutcome.FAILED,
            }:
                if cursor != len(direct) - 1:
                    raise _trace_error()
                break
            else:
                raise _trace_error()
        elif guard.outcome is TraceSpanOutcome.REJECTED:
            if len(guard.causes) != 1 or any(
                cause.origin_stage is not TraceStage.AGENT_2_DECISION_GUARD
                or (
                    cause.reason_code == "premature_completion"
                    and cause.kind is not TraceCauseKind.POLICY_BLOCK
                )
                or (
                    cause.reason_code == "invalid_model_decision"
                    and cause.kind is not TraceCauseKind.VALIDATION_FAILURE
                )
                or cause.reason_code
                not in {"premature_completion", "invalid_model_decision"}
                for cause in guard.causes
            ):
                raise _trace_error()
            invalid_count += 1
            retry_expected = True
        elif guard.outcome in {TraceSpanOutcome.FAILED, TraceSpanOutcome.BLOCKED}:
            if not guard.causes or cursor != len(direct) - 1:
                raise _trace_error()
            if any(
                cause.reason_code in {"invalid_model_decision", "premature_completion"}
                for cause in guard.causes
            ):
                invalid_count += 1
            break
        else:
            raise _trace_error()

        if invalid_count > MAX_INVALID_DECISIONS:
            raise _trace_error()

    finalize = direct[-1]
    if cursor != len(direct) - 1 or attempt == 0:
        raise _trace_error()
    if profile == "released_deep":
        if (
            finalize.outcome is not TraceSpanOutcome.SUCCEEDED
            or finalize.causes
            or outer.outcome is not TraceSpanOutcome.SUCCEEDED
            or actions[-1] != ("complete", None)
            or successful_tools
            not in (
                [
                    "normalize_paystub_income",
                    "normalize_w2_income",
                    "compare_income_sources",
                ],
                [
                    "normalize_w2_income",
                    "normalize_paystub_income",
                    "compare_income_sources",
                ],
            )
        ):
            raise _trace_error()
    else:
        expected_actions = [
            ("call_tool", "normalize_paystub_income"),
            ("complete", None),
            ("complete", None),
        ]
        expected_guard_outcomes = [
            TraceSpanOutcome.ACCEPTED,
            TraceSpanOutcome.REJECTED,
            TraceSpanOutcome.FAILED,
        ]
        if (
            finalize.outcome is not TraceSpanOutcome.FAILED
            or finalize.causes
            or outer.outcome is not TraceSpanOutcome.FAILED
            or attempt != 3
            or tool_call_count != 1
            or actions != expected_actions
            or [guard.outcome for guard in guards] != expected_guard_outcomes
            or _cause_keys(guards[1])
            != (
                (
                    TraceStage.AGENT_2_DECISION_GUARD,
                    TraceCauseKind.POLICY_BLOCK,
                    "premature_completion",
                ),
            )
            or _cause_keys(guards[2])
            != (
                (
                    TraceStage.AGENT_2_DECISION_GUARD,
                    TraceCauseKind.POLICY_BLOCK,
                    "premature_completion",
                ),
                (
                    TraceStage.AGENT_2_DECISION_GUARD,
                    TraceCauseKind.VALIDATION_FAILURE,
                    "invalid_model_decision",
                ),
            )
        ):
            raise _trace_error()
    if (
        tool_call_count != review.tool_call_count
        or invalid_count != review.invalid_decision_count
    ):
        raise _trace_error()
    return attempt, tool_call_count


def _validate_agent3_path(
    children: dict[str, list[SanitizedTraceSpan]],
    outer: SanitizedTraceSpan | None,
    profile: Task2TraceProfile,
    review: _Task2ReviewSummary,
) -> int:
    if outer is None:
        if review.critic_attempt_count or review.critic_repair_count:
            raise _trace_error()
        return 0
    attempts = _ordered_siblings(children.get(outer.span_id, ()))
    if not 1 <= len(attempts) <= MAX_CRITIC_MODEL_ATTEMPTS:
        raise _trace_error()
    if attempts[0].stage is not TraceStage.AGENT_3_MODEL_INITIAL:
        raise _trace_error()
    if len(attempts) == 2 and attempts[1].stage is not TraceStage.AGENT_3_MODEL_REPAIR:
        raise _trace_error()
    if any(children.get(attempt.span_id) for attempt in attempts):
        raise _trace_error()
    if (
        len(attempts) != review.critic_attempt_count
        or len(attempts) - 1 != review.critic_repair_count
    ):
        raise _trace_error()
    initial = attempts[0]
    if len(attempts) == 1:
        if initial.outcome is not TraceSpanOutcome.SUCCEEDED or initial.causes:
            raise _trace_error()
    else:
        repair = attempts[1]
        initial_cause = initial.causes[0] if len(initial.causes) == 1 else None
        if (
            initial.outcome is not TraceSpanOutcome.REJECTED
            or initial_cause is None
            or initial_cause.origin_stage is not TraceStage.AGENT_3_MODEL_INITIAL
            or initial_cause.reason_code
            not in (_INVALID_MODEL_REASONS | {"contradictory_decision"})
            or (
                initial_cause.reason_code == "contradictory_decision"
                and initial_cause.kind is not TraceCauseKind.POLICY_BLOCK
            )
            or (
                initial_cause.reason_code in _INVALID_MODEL_REASONS
                and initial_cause.kind is not TraceCauseKind.VALIDATION_FAILURE
            )
            or repair.outcome is not TraceSpanOutcome.SUCCEEDED
            or repair.causes
        ):
            raise _trace_error()
    if profile != "released_deep" or outer.outcome is not TraceSpanOutcome.SUCCEEDED:
        raise _trace_error()
    return len(attempts)


def _validate_deep_trace(
    safe: tuple[SanitizedTraceSpan, ...],
    root: SanitizedTraceSpan,
    children: dict[str, list[SanitizedTraceSpan]],
    profile: Task2TraceProfile,
    review: _Task2ReviewSummary,
) -> None:
    outer_agent2 = next(
        span for span in safe if span.stage is TraceStage.AGENT_2_VERIFICATION
    )
    outer_agent3 = next(
        (span for span in safe if span.stage is TraceStage.AGENT_3_CRITIC),
        None,
    )
    agent2_attempts, tool_calls = _validate_agent2_path(
        children,
        outer_agent2,
        profile,
        review,
    )
    critic_attempts = _validate_agent3_path(
        children,
        outer_agent3,
        profile,
        review,
    )
    expected_count = (
        _span_count_for_profile(profile)
        + 2
        + (3 * agent2_attempts)
        + (2 * tool_calls)
        + critic_attempts
    )
    if len(safe) != expected_count or review.trace_span_count != expected_count:
        raise _trace_error()

    deep_spans = [span for span in safe if span.stage in _DEEP_STAGES]
    expected_deep_ids: set[str] = set()
    for span in children.get(outer_agent2.span_id, ()):
        expected_deep_ids.add(span.span_id)
        expected_deep_ids.update(
            child.span_id for child in children.get(span.span_id, ())
        )
    if outer_agent3 is not None:
        expected_deep_ids.update(
            span.span_id for span in children.get(outer_agent3.span_id, ())
        )
    if {span.span_id for span in deep_spans} != expected_deep_ids:
        raise _trace_error()

    non_root_causes = {
        key
        for span in safe
        if span is not root
        for key in _cause_keys(span)
    }
    root_causes = _cause_keys(root)
    if len(root_causes) != len(set(root_causes)) or set(root_causes) != non_root_causes:
        raise _trace_error()


def _validate_projected_contract(
    runs: Sequence[_ProjectedRun],
    review: _Task2ReviewSummary,
    profile: Task2TraceProfile,
) -> None:
    span_ids = {run.id: f"{index + 1:016x}" for index, run in enumerate(runs)}
    spans: list[SanitizedTraceSpan] = []
    for run in runs:
        details = _source_details_from_outputs(run.outputs)
        duration_ms = int((run.end_time - run.start_time).total_seconds() * 1_000)
        spans.append(
            SanitizedTraceSpan(
                trace_id="f" * 32,
                span_id=span_ids[run.id],
                parent_span_id=(
                    span_ids[run.parent_run_id]
                    if run.parent_run_id is not None
                    else None
                ),
                stage=TraceStage(run.name),
                outcome=TraceSpanOutcome(run.outputs.outcome),
                started_at=run.start_time,
                ended_at=run.end_time,
                duration_ms=duration_ms,
                document_type=run.outputs.document_type,
                causes=tuple(
                    SanitizedTraceCause(
                        origin_stage=TraceStage(cause.origin_stage),
                        kind=TraceCauseKind(cause.kind),
                        reason_code=cause.reason_code,
                    )
                    for cause in run.outputs.causes
                ),
                details=details,
            )
        )
    _validated_tree(tuple(spans), profile=profile, review=review)


def _timestamp_segment(value: datetime, run_id: UUID) -> str:
    timestamp = value.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{timestamp}{run_id}"


def _safe_summary(
    outcome: IncomeReviewOutcome,
    *,
    trace_span_count: int,
) -> _Task2ReviewSummary:
    """Select only bounded, closed review fields without judging correctness."""

    try:
        safe = IncomeReviewOutcome.model_validate(
            outcome.model_dump(mode="python", warnings="none")
        )
        return _Task2ReviewSummary(
            status=safe.status,
            release_allowed=safe.release_allowed,
            final_reason_code=safe.final_reason_code,
            document_types=safe.document_types,
            verification_status=safe.verification_status,
            failure_code=safe.failure_code,
            upstream_failure_codes=safe.upstream_failure_codes,
            handoff_failure_code=safe.handoff_failure_code,
            verification_failure_code=safe.verification_failure_code,
            critic_handoff_failure_code=safe.critic_handoff_failure_code,
            critic_status=safe.critic_status,
            critic_disposition=safe.critic_disposition,
            critic_reason_code=safe.critic_reason_code,
            critic_failure_code=safe.critic_failure_code,
            tool_call_count=safe.tool_call_count,
            invalid_decision_count=safe.invalid_decision_count,
            critic_attempt_count=safe.critic_attempt_count,
            critic_repair_count=safe.critic_repair_count,
            trace_span_count=trace_span_count,
        )
    except Exception:
        raise _trace_error() from None


def _summary(
    outcome: IncomeReviewOutcome,
    *,
    trace_span_count: int,
    detailed: bool,
) -> tuple[_Task2ReviewSummary, Task2TraceProfile]:
    """Evaluate the existing Task 2 expected behavior without exporting."""

    summary = _safe_summary(outcome, trace_span_count=trace_span_count)
    try:
        return summary, _profile_from_review(summary, detailed=detailed)
    except Exception:
        raise _trace_error() from None


def evaluate_task2_trace_before_upload(
    *,
    outcome: IncomeReviewOutcome,
    spans: Sequence[SanitizedTraceSpan],
) -> Task2PreUploadQualityResult:
    """Calculate the current one-case quality verdict without network access."""

    try:
        safe_outcome = IncomeReviewOutcome.model_validate(
            outcome.model_dump(mode="python", warnings="none")
        )
        safe_spans = _revalidate_spans(spans)
    except Exception:
        raise _trace_error() from None

    outcome_match = int(
        safe_outcome.status == WorkflowStatus.RELEASED
        and safe_outcome.final_reason_code
        == IncomeReviewReasonCode.CONSISTENT_INCOME_GROUNDED
        and set(safe_outcome.document_types)
        == {DocumentType.PAY_STUB, DocumentType.TAX_FORM}
        and safe_outcome.verification_status == VerificationStatus.CONSISTENT
        and safe_outcome.critic_status == CriticStatus.COMPLETED
        and safe_outcome.critic_disposition == CriticDisposition.GROUNDED
        and safe_outcome.critic_reason_code
        == CriticReasonCode.EVIDENCE_CONSISTENT
    )
    policy_route_match = int(
        safe_outcome.release_allowed is True
        and safe_outcome.failure_code is None
        and not safe_outcome.upstream_failure_codes
        and safe_outcome.handoff_failure_code is None
        and safe_outcome.verification_failure_code is None
        and safe_outcome.critic_handoff_failure_code is None
        and safe_outcome.critic_failure_code is None
    )
    model_decision_count = sum(
        span.stage is TraceStage.AGENT_2_MODEL_DECISION for span in safe_spans
    )
    resource_bounds_pass = int(
        safe_outcome.tool_call_count <= MAX_VERIFICATION_TOOL_CALLS
        and model_decision_count <= MAX_VERIFICATION_MODEL_DECISIONS
        # The terminal failure record includes the invalid decision that
        # exhausts the one-repair budget, so the bounded observed count is two.
        and safe_outcome.invalid_decision_count <= MAX_INVALID_DECISIONS + 1
        and safe_outcome.critic_attempt_count <= MAX_CRITIC_MODEL_ATTEMPTS
        and safe_outcome.critic_repair_count <= MAX_CRITIC_REPAIR_ATTEMPTS
        and len(safe_spans) <= TASK3_MAX_SPAN_COUNT
    )

    detailed = any(span.stage in _DEEP_STAGES for span in safe_spans)
    profile: Task2TraceProfile | None = None
    trace_completeness_pass = 0
    try:
        review, profile = _summary(
            safe_outcome,
            trace_span_count=len(safe_spans),
            detailed=detailed,
        )
        _validated_tree(safe_spans, profile=profile, review=review)
        trace_completeness_pass = int(detailed)
    except Task2TraceError:
        profile = None

    trajectory_match = int(
        profile == "released_deep"
        and safe_outcome.tool_call_count == 3
        and model_decision_count == 4
        and safe_outcome.invalid_decision_count == 0
        and safe_outcome.critic_attempt_count == 1
        and safe_outcome.critic_repair_count == 0
    )
    return build_task2_pre_upload_quality_result(
        outcome_match=outcome_match,
        policy_route_match=policy_route_match,
        trajectory_match=trajectory_match,
        resource_bounds_pass=resource_bounds_pass,
        trace_completeness_pass=trace_completeness_pass,
    )


def _project_task2_trace(
    *,
    case_id: str,
    outcome: IncomeReviewOutcome,
    spans: Sequence[SanitizedTraceSpan],
    quality: Task2PreUploadQualityResult,
    enforce_expected_profile: bool,
    evaluation_attempt_id: UUID,
) -> Task2TraceProjection:
    """Project one admitted trace, optionally retaining the legacy exact proof."""

    if case_id != TASK2_CASE_ID or type(outcome) is not IncomeReviewOutcome:
        raise _trace_error()
    safe_input = _revalidate_spans(spans)
    detailed = any(span.stage in _DEEP_STAGES for span in safe_input)
    if enforce_expected_profile:
        review_summary, profile = _summary(
            outcome,
            trace_span_count=len(safe_input),
            detailed=detailed,
        )
        safe, root, children = _validated_tree(
            safe_input,
            profile=profile,
            review=review_summary,
        )
    else:
        review_summary = _safe_summary(
            outcome,
            trace_span_count=len(safe_input),
        )
        profile = None
        safe, root, children = _structural_tree(safe_input)
    trace_id = uuid4()
    run_ids = {
        span.span_id: (
            trace_id
            if span is root
            else uuid5(trace_id, f"financial-reviewer-task2:{span.span_id}")
        )
        for span in safe
    }
    dotted_orders: dict[str, str] = {}
    parent_first: list[SanitizedTraceSpan] = []

    def append_tree(span: SanitizedTraceSpan, parent_order: str | None) -> None:
        segment = _timestamp_segment(span.started_at, run_ids[span.span_id])
        dotted_order = segment if parent_order is None else f"{parent_order}.{segment}"
        dotted_orders[span.span_id] = dotted_order
        parent_first.append(span)
        for child in sorted(
            children.get(span.span_id, ()),
            key=lambda item: (item.started_at, item.span_id),
        ):
            append_tree(child, dotted_order)

    append_tree(root, None)
    projected_runs: list[_ProjectedRun] = []
    for span in parent_first:
        detail_values = _details(span)
        input_tokens = detail_values.pop("input_token_count", None)
        output_tokens = detail_values.pop("output_token_count", None)
        usage_metadata = None
        if input_tokens is not None and output_tokens is not None:
            usage_metadata = _ProjectedUsageMetadata(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            )
        projected_runs.append(
            _ProjectedRun(
                id=run_ids[span.span_id],
                trace_id=trace_id,
                parent_run_id=(
                    run_ids[span.parent_span_id]
                    if span.parent_span_id is not None
                    else None
                ),
                dotted_order=dotted_orders[span.span_id],
                name=span.stage,
                run_type=_run_type_for_stage(span.stage),
                inputs=(
                    _Task2RootInputs(
                        case_id=TASK2_CASE_ID,
                        evaluation_attempt_id=evaluation_attempt_id,
                    )
                    if span is root
                    else _Task2ChildInputs()
                ),
                outputs=_ProjectedOutputs(
                    operation_kind=operation_kind_for_stage(span.stage),
                    outcome=span.outcome,
                    document_type=span.document_type,
                    causes=tuple(
                        _ProjectedCause(
                            origin_stage=cause.origin_stage,
                            kind=cause.kind,
                            reason_code=cause.reason_code,
                        )
                        for cause in span.causes
                    ),
                    details=(
                        _ProjectedDetails.model_validate(detail_values)
                        if detail_values
                        else None
                    ),
                    usage_metadata=usage_metadata,
                    review=review_summary if span is root else None,
                    evaluation=quality if span is root else None,
                ),
                start_time=span.started_at,
                end_time=span.ended_at,
            )
        )
    runs = tuple(projected_runs)
    try:
        return Task2TraceProjection(
            trace_id=trace_id,
            root_run_id=trace_id,
            expected_profile=profile,
            runs=runs,
        )
    except (TypeError, ValueError, ValidationError):
        raise _trace_error() from None


def project_task2_trace(
    *,
    case_id: str,
    outcome: IncomeReviewOutcome,
    spans: Sequence[SanitizedTraceSpan],
    evaluation_attempt_id: UUID | None = None,
) -> Task2TraceProjection:
    """Create the legacy exact Task 2 projection for deterministic evaluation."""

    quality = evaluate_task2_trace_before_upload(
        outcome=outcome,
        spans=spans,
    )
    return _project_task2_trace(
        case_id=case_id,
        outcome=outcome,
        spans=spans,
        quality=quality,
        enforce_expected_profile=True,
        evaluation_attempt_id=evaluation_attempt_id or uuid4(),
    )


def project_task2_observed_trace(
    *,
    case_id: str,
    outcome: IncomeReviewOutcome,
    spans: Sequence[SanitizedTraceSpan],
    quality: Task2PreUploadQualityResult,
    admission: TraceAdmissionRecord,
) -> Task2TraceProjection:
    """Project any admitted trace regardless of its pre-upload quality score."""

    try:
        if type(admission) is not TraceAdmissionRecord:
            raise TypeError
        safe_admission = TraceAdmissionRecord.model_validate(
            admission.model_dump(mode="python", warnings="none")
        )
        if type(quality) is not Task2PreUploadQualityResult:
            raise TypeError
        safe_quality = Task2PreUploadQualityResult.model_validate(
            quality.model_dump(mode="python", warnings="none")
        )
        if (
            safe_admission.status != "accepted"
            or safe_admission.export_disposition != "full_trace"
        ):
            raise TypeError
    except Exception:
        raise _trace_error() from None
    return _project_task2_trace(
        case_id=case_id,
        outcome=outcome,
        spans=spans,
        quality=safe_quality,
        enforce_expected_profile=False,
        evaluation_attempt_id=safe_admission.attempt_id,
    )


def _allow_task2_inputs(value: dict) -> dict:
    """Second-pass SDK filter for the fixed case ID or an empty child input."""

    try:
        if value == {}:
            return _Task2ChildInputs.model_validate(value).model_dump()
        return _Task2RootInputs.model_validate(value).model_dump()
    except Exception:
        raise _trace_error() from None


def _allow_task2_outputs(value: dict) -> dict:
    """Second-pass SDK filter for the closed span output contract."""

    try:
        return _ProjectedOutputs.model_validate(value).model_dump(
            mode="json",
            exclude_none=True,
            warnings="none",
        )
    except Exception:
        raise _trace_error() from None


def _allow_task2_admission_inputs(value: dict) -> dict:
    """Second-pass filter for a standalone safe admission marker."""

    try:
        return _Task2AdmissionMarkerInputs.model_validate(value).model_dump(
            mode="json",
            warnings="none",
        )
    except Exception:
        raise _trace_error() from None


def _allow_task2_admission_outputs(value: dict) -> dict:
    """Second-pass filter for the marker's closed rejection classification."""

    try:
        return _Task2AdmissionMarkerOutputs.model_validate(value).model_dump(
            mode="json",
            warnings="none",
        )
    except Exception:
        raise _trace_error() from None


@contextmanager
def _silent_sdk() -> Iterator[None]:
    """Prevent third-party exception text from reaching evaluation output."""

    suppressed_stdout = io.StringIO()
    suppressed_stderr = io.StringIO()
    sdk_logger = logging.getLogger("langsmith.client")

    class _DropAll(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            return False

    drop_all = _DropAll()
    sdk_logger.addFilter(drop_all)
    try:
        with warnings.catch_warnings(), redirect_stdout(
            suppressed_stdout
        ), redirect_stderr(suppressed_stderr):
            warnings.simplefilter("ignore")
            yield
    finally:
        sdk_logger.removeFilter(drop_all)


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
        or not parsed.path.startswith("/")
        or bool(parsed.query)
        or bool(parsed.fragment)
    ):
        return None
    return value


def _same_utc_time(actual: object, expected: datetime) -> bool:
    return (
        isinstance(actual, datetime)
        and actual.tzinfo is not None
        and actual.utcoffset() is not None
        and actual.astimezone(timezone.utc) == expected.astimezone(timezone.utc)
    )


def _expected_token_rollups(
    runs: Sequence[_ProjectedRun],
) -> dict[UUID, tuple[int, int, int]]:
    """Derive LangSmith's inclusive child-token totals for every run."""

    by_id = {run.id: run for run in runs}
    children: dict[UUID, list[UUID]] = defaultdict(list)
    for run in runs:
        if run.parent_run_id is not None:
            children[run.parent_run_id].append(run.id)
    totals: dict[UUID, tuple[int, int, int]] = {}

    def rollup(run_id: UUID) -> tuple[int, int, int]:
        existing = totals.get(run_id)
        if existing is not None:
            return existing
        usage = by_id[run_id].outputs.usage_metadata
        input_tokens = usage.input_tokens if usage is not None else 0
        output_tokens = usage.output_tokens if usage is not None else 0
        for child_id in children.get(run_id, ()):
            child_input, child_output, _child_total = rollup(child_id)
            input_tokens += child_input
            output_tokens += child_output
        result = (input_tokens, output_tokens, input_tokens + output_tokens)
        totals[run_id] = result
        return result

    for projected_run in runs:
        rollup(projected_run.id)
    return totals


def _verify_readback(
    projection: Task2TraceProjection,
    observed: Sequence[object],
) -> str | None:
    expected = {str(run.id): run for run in projection.runs}
    expected_token_rollups = _expected_token_rollups(projection.runs)
    if len(observed) != len(projection.runs):
        raise _trace_error("verification_failed")
    by_id: dict[str, object] = {}
    try:
        for run in observed:
            run_id = str(run.id)
            if run_id in by_id:
                raise TypeError
            by_id[run_id] = run
        if set(by_id) != set(expected):
            raise TypeError
        session_ids = {
            str(run.session_id)
            for run in by_id.values()
            if getattr(run, "session_id", None) is not None
        }
        if len(session_ids) != 1:
            raise TypeError
        for run_id, expected_run in expected.items():
            actual = by_id[run_id]
            usage = expected_run.outputs.usage_metadata
            actual_prompt_tokens = getattr(actual, "prompt_tokens", None)
            actual_completion_tokens = getattr(actual, "completion_tokens", None)
            actual_total_tokens = getattr(actual, "total_tokens", None)
            actual_token_values = (
                actual_prompt_tokens,
                actual_completion_tokens,
                actual_total_tokens,
            )
            expected_token_values = expected_token_rollups[expected_run.id]
            if (
                str(actual.trace_id) != str(expected_run.trace_id)
                or (
                    str(actual.parent_run_id)
                    if actual.parent_run_id is not None
                    else None
                )
                != (
                    str(expected_run.parent_run_id)
                    if expected_run.parent_run_id is not None
                    else None
                )
                or actual.name != expected_run.name
                or actual.run_type != expected_run.run_type
                or actual.dotted_order != expected_run.dotted_order
                or not _same_utc_time(actual.start_time, expected_run.start_time)
                or not _same_utc_time(actual.end_time, expected_run.end_time)
                or actual.inputs
                != expected_run.inputs.model_dump(mode="json", warnings="none")
                or actual.outputs
                != expected_run.outputs.model_dump(
                    mode="json", exclude_none=True, warnings="none"
                )
                or (
                    (usage is not None or any(value is not None for value in actual_token_values))
                    and actual_token_values != expected_token_values
                )
            ):
                raise TypeError
        root = by_id[str(projection.root_run_id)]
        return _safe_trace_url(getattr(root, "url", None))
    except Task2TraceError:
        raise
    except Exception:
        raise _trace_error("verification_failed") from None


def _build_task2_client(
    *,
    settings: LangSmithEvalSettings,
    session: _Task2PinnedSession,
    hide_inputs: Callable[[dict], dict],
    hide_outputs: Callable[[dict], dict],
    on_error: Callable[[Exception], None],
) -> Client:
    """Construct the common pinned client for a full trace or safe marker."""

    return _Task2LangSmithClient(
        api_url=settings.api_url,
        api_key=settings.api_key.get_secret_value(),
        workspace_id=(str(settings.workspace_id) if settings.workspace_id else ""),
        session=session,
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
        hide_inputs=hide_inputs,
        hide_outputs=hide_outputs,
        hide_metadata=True,
        omit_traced_runtime_info=True,
        info={},
        tracing_mode="langsmith",
        tracing_sampling_rate=1.0,
        max_batch_size_bytes=_MAX_BATCH_SIZE_BYTES,
        tracing_error_callback=on_error,
    )


def _admission_marker_run(
    admission: TraceAdmissionRecord,
) -> _Task2AdmissionMarkerRun:
    """Build a fresh marker without accepting a case, outcome, or span payload."""

    try:
        safe = TraceAdmissionRecord.model_validate(
            admission.model_dump(mode="python", warnings="none")
        )
        if (
            safe.status != "rejected"
            or safe.export_disposition != "safe_marker"
            or safe.reason_code == "case_not_authorized"
            or safe.reason_code is None
        ):
            raise TypeError
        run_id = uuid4()
        return _Task2AdmissionMarkerRun(
            id=run_id,
            trace_id=run_id,
            dotted_order=_timestamp_segment(safe.occurred_at, run_id),
            inputs=_Task2AdmissionMarkerInputs(
                evaluation_attempt_id=safe.attempt_id,
            ),
            outputs=_Task2AdmissionMarkerOutputs(reason_code=safe.reason_code),
            start_time=safe.occurred_at,
            end_time=safe.occurred_at,
        )
    except Exception:
        raise _trace_error() from None


def _verify_admission_marker_readback(
    expected: _Task2AdmissionMarkerRun,
    observed: Sequence[object],
) -> str | None:
    """Verify the exact one-run marker without reading any rejected source object."""

    try:
        if len(observed) != 1:
            raise TypeError
        actual = observed[0]
        if (
            str(actual.id) != str(expected.id)
            or str(actual.trace_id) != str(expected.trace_id)
            or actual.parent_run_id is not None
            or actual.name != expected.name
            or actual.run_type != expected.run_type
            or actual.dotted_order != expected.dotted_order
            or not _same_utc_time(actual.start_time, expected.start_time)
            or not _same_utc_time(actual.end_time, expected.end_time)
            or actual.inputs
            != expected.inputs.model_dump(mode="json", warnings="none")
            or actual.outputs
            != expected.outputs.model_dump(mode="json", warnings="none")
            or getattr(actual, "session_id", None) is None
            or any(
                getattr(actual, field, None) is not None
                for field in ("prompt_tokens", "completion_tokens", "total_tokens")
            )
        ):
            raise TypeError
        return _safe_trace_url(getattr(actual, "url", None))
    except Exception:
        raise _trace_error("verification_failed") from None


def _upload_task2_admission_marker(
    *,
    settings: LangSmithEvalSettings,
    case_permit: object,
    admission: TraceAdmissionRecord,
) -> Task2AdmissionMarkerReceipt:
    """Record an authorized rejection without accepting the rejected trace."""

    if not _is_task2_export_permit(case_permit):
        raise _trace_error("case_not_allowed")
    try:
        ensure_cloud_tracing_disabled()
        validated_settings = validate_langsmith_eval_settings(settings)
    except (
        AttributeError,
        TypeError,
        ValueError,
        ValidationError,
        UnsafeRuntimeConfigurationError,
        LangSmithEvalConfigurationError,
    ):
        raise _trace_error("configuration_invalid") from None
    marker = _admission_marker_run(admission)
    upload_failed = False

    def record_upload_failure(_error: Exception) -> None:
        nonlocal upload_failed
        upload_failed = True

    session = _Task2PinnedSession()
    client: Client | None = None
    try:
        try:
            with _silent_sdk():
                client = _build_task2_client(
                    settings=validated_settings,
                    session=session,
                    hide_inputs=_allow_task2_admission_inputs,
                    hide_outputs=_allow_task2_admission_outputs,
                    on_error=record_upload_failure,
                )
                client.batch_ingest_runs(create=[marker.sdk_run()])
            if upload_failed:
                raise _trace_error("upload_failed")
        except Task2TraceError:
            raise
        except Exception:
            raise _trace_error("upload_failed") from None

        trace_url: str | None = None
        verification_failure: Task2TraceError | None = None
        for delay_seconds in _READBACK_DELAYS_SECONDS:
            if delay_seconds:
                sleep(delay_seconds)
            try:
                with _silent_sdk():
                    observed = tuple(
                        client.list_runs(
                            trace_id=marker.trace_id,
                            run_ids=(marker.id,),
                            select=(
                                "id",
                                "name",
                                "start_time",
                                "end_time",
                                "run_type",
                                "trace_id",
                                "parent_run_id",
                                "session_id",
                                "dotted_order",
                                "inputs",
                                "outputs",
                                "prompt_tokens",
                                "completion_tokens",
                                "total_tokens",
                                "app_path",
                            ),
                            limit=2,
                        )
                    )
                    trace_url = _verify_admission_marker_readback(marker, observed)
                verification_failure = None
                break
            except Task2TraceError as exc:
                verification_failure = exc
            except Exception:
                verification_failure = _trace_error("verification_failed")
        if verification_failure is not None:
            raise verification_failure
        return Task2AdmissionMarkerReceipt(
            admission_attempt_id=admission.attempt_id,
            trace_id=marker.trace_id,
            reason_code=admission.reason_code,
            trace_url=trace_url,
        )
    finally:
        try:
            if client is not None:
                with _silent_sdk():
                    client.close(timeout=0)
            else:
                session.close()
        except Exception:
            session.close()


def _upload_task2_trace(
    *,
    settings: LangSmithEvalSettings,
    case_permit: object,
    outcome: IncomeReviewOutcome,
    spans: Sequence[SanitizedTraceSpan],
    admission: TraceAdmissionRecord,
    quality: Task2PreUploadQualityResult,
) -> Task2TraceReceipt:
    """Private transport helper used only by the causal Task 2 runner path."""

    if not _is_task2_export_permit(case_permit):
        raise _trace_error("case_not_allowed")
    try:
        ensure_cloud_tracing_disabled()
        validated_settings = validate_langsmith_eval_settings(settings)
    except (
        AttributeError,
        TypeError,
        ValueError,
        ValidationError,
        UnsafeRuntimeConfigurationError,
        LangSmithEvalConfigurationError,
    ):
        raise _trace_error("configuration_invalid") from None

    try:
        safe_admission = TraceAdmissionRecord.model_validate(
            admission.model_dump(mode="python", warnings="none")
        )
        safe_quality = Task2PreUploadQualityResult.model_validate(
            quality.model_dump(mode="python", warnings="none")
        )
    except Exception:
        raise _trace_error() from None
    safe_projection = project_task2_observed_trace(
        case_id=TASK2_CASE_ID,
        outcome=outcome,
        spans=spans,
        admission=safe_admission,
        quality=safe_quality,
    )

    upload_failed = False

    def record_upload_failure(_error: Exception) -> None:
        nonlocal upload_failed
        upload_failed = True

    session = _Task2PinnedSession()
    client: Client | None = None
    try:
        try:
            with _silent_sdk():
                client = _build_task2_client(
                    settings=validated_settings,
                    session=session,
                    hide_inputs=_allow_task2_inputs,
                    hide_outputs=_allow_task2_outputs,
                    on_error=record_upload_failure,
                )
        except Task2TraceError:
            raise
        except Exception:
            raise _trace_error("upload_failed") from None

        try:
            with _silent_sdk():
                client.batch_ingest_runs(create=safe_projection.sdk_runs())
            if upload_failed:
                raise _trace_error("upload_failed")
        except Task2TraceError:
            raise
        except Exception:
            raise _trace_error("upload_failed") from None

        trace_url: str | None = None
        verification_failure: Task2TraceError | None = None
        for delay_seconds in _READBACK_DELAYS_SECONDS:
            if delay_seconds:
                sleep(delay_seconds)
            try:
                with _silent_sdk():
                    observed = tuple(
                        client.list_runs(
                            trace_id=safe_projection.trace_id,
                            run_ids=tuple(run.id for run in safe_projection.runs),
                            select=(
                                "id",
                                "name",
                                "start_time",
                                "end_time",
                                "run_type",
                                "trace_id",
                                "parent_run_id",
                                "session_id",
                                "dotted_order",
                                "inputs",
                                "outputs",
                                "prompt_tokens",
                                "completion_tokens",
                                "total_tokens",
                                "app_path",
                            ),
                            limit=len(safe_projection.runs) + 1,
                        )
                    )
                    trace_url = _verify_readback(safe_projection, observed)
                verification_failure = None
                break
            except Task2TraceError as exc:
                verification_failure = exc
            except Exception:
                verification_failure = _trace_error("verification_failed")
        if verification_failure is not None:
            raise verification_failure

        return Task2TraceReceipt(
            trace_id=safe_projection.trace_id,
            root_run_id=safe_projection.root_run_id,
            span_count=len(safe_projection.runs),
            verified_run_count=len(safe_projection.runs),
            trace_url=trace_url,
        )
    finally:
        try:
            if client is not None:
                with _silent_sdk():
                    client.close(timeout=0)
            else:
                session.close()
        except Exception:
            session.close()


__all__ = [
    "TASK2_AGENT2_FAILURE_SPAN_COUNT",
    "TASK2_EXPECTED_SPAN_COUNT",
    "TASK3_AGENT2_FAILURE_SPAN_COUNT",
    "TASK3_CRITIC_REPAIR_SPAN_COUNT",
    "TASK3_EXPECTED_SPAN_COUNT",
    "TASK3_MAX_SPAN_COUNT",
    "BufferedSanitizedTraceSink",
    "Task2AdmissionMarkerReceipt",
    "Task2TraceError",
    "Task2TraceProjection",
    "Task2TraceReceipt",
    "evaluate_task2_trace_before_upload",
    "project_task2_observed_trace",
    "project_task2_trace",
]
