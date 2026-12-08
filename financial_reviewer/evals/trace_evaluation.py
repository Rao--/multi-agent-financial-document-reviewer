"""Classify trace admission and hold deterministic pre-upload quality scores.

This module is deliberately vendor- and network-free.  It accepts only the
reviewer's already-sanitized closed models, validates their schema and generic
tree integrity, and returns a small decision record that cannot represent
document content, prompts, model output, financial values, or arbitrary
metadata.

Admission answers whether a payload is safe and structurally trustworthy
enough to export.  Quality answers whether an admitted execution behaved as an
evaluation case expected.  A failing quality score is evidence to upload; it
must never be interpreted as an admission rejection.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Annotated, Literal, Self, cast
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from financial_reviewer.local.observability import (
    ErrorCode,
    SafeEventMetadata,
    SafeLogEvent,
)
from financial_reviewer.local.telemetry import SanitizedTraceSpan
from financial_reviewer.local.telemetry import TraceStage
from financial_reviewer.orchestration.income_review import IncomeReviewOutcome


# This is the existing absolute Task 3 trace ceiling, not an expected happy-path
# count.  Smaller connected trees remain admissible so completeness can be
# evaluated without suppressing useful failure evidence.
TASK2_MAX_ADMITTED_SPANS = 57
# LangSmith's bounded dotted-order contract supports the root plus three
# descendant levels. Admission owns this generic ceiling so a trace cannot be
# accepted and then become unprojectable solely because it is too deep.
TASK2_MAX_ADMITTED_DEPTH = 4

TraceAdmissionStatus = Literal["accepted", "rejected"]
TraceAdmissionReasonCode = Literal[
    "privacy_violation",
    "schema_invalid",
    "hierarchy_invalid",
    "case_not_authorized",
]
TraceExportDisposition = Literal["full_trace", "safe_marker", "local_only"]
BinaryQualityScore = Annotated[int, Field(strict=True, ge=0, le=1)]

_ADMISSION_ERROR_CODES: dict[TraceAdmissionReasonCode, str] = {
    "privacy_violation": "TRACE_PRIVACY_VIOLATION",
    "schema_invalid": "TRACE_SCHEMA_INVALID",
    "hierarchy_invalid": "TRACE_HIERARCHY_INVALID",
    "case_not_authorized": "EVALUATION_CASE_NOT_AUTHORIZED",
}


class _ClosedModel(BaseModel):
    """Apply the same immutable strict policy to every outbound-safe result."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )


class TraceAdmissionRecord(_ClosedModel):
    """One PII-free decision about whether a candidate trace may be exported.

    ``attempt_id`` is a fresh UUIDv4 used only to correlate this local decision
    with either the full exported trace or a one-run safe rejection marker.  It
    must never be derived from a case, document, user, or business identifier.
    """

    record_schema_version: Literal["1"] = "1"
    attempt_id: UUID = Field(default_factory=uuid4)
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: TraceAdmissionStatus
    reason_code: TraceAdmissionReasonCode | None = None
    export_disposition: TraceExportDisposition

    @field_validator("attempt_id")
    @classmethod
    def require_random_attempt_id(cls, value: UUID) -> UUID:
        if value.version != 4:
            raise ValueError("trace admission attempt ID must be UUIDv4")
        return value

    @field_validator("occurred_at")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("trace admission timestamp must be timezone-aware")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        if self.status == "accepted":
            if self.reason_code is not None or self.export_disposition != "full_trace":
                raise ValueError("accepted traces require the full-trace disposition")
            return self

        if self.reason_code is None:
            raise ValueError("rejected traces require a closed reason code")
        expected_disposition: TraceExportDisposition = (
            "local_only"
            if self.reason_code == "case_not_authorized"
            else "safe_marker"
        )
        if self.export_disposition != expected_disposition:
            raise ValueError("rejected trace disposition is inconsistent")
        return self


class Task2PreUploadQualityResult(_ClosedModel):
    """Closed deterministic scores calculated after admission, before upload.

    A zero is a reportable quality observation, not permission to suppress the
    admitted trace.  ``quality_pass`` is derived from the five individual
    checks and cannot be independently forged.
    """

    result_schema_version: Literal["1"] = "1"
    evaluator_version: Literal["task2-pre-upload-v1"] = "task2-pre-upload-v1"
    evaluated_before_upload: Literal[True] = True
    outcome_match: BinaryQualityScore
    policy_route_match: BinaryQualityScore
    trajectory_match: BinaryQualityScore
    resource_bounds_pass: BinaryQualityScore
    trace_completeness_pass: BinaryQualityScore
    quality_pass: bool

    @model_validator(mode="after")
    def validate_derived_result(self) -> Self:
        expected = all(
            score == 1
            for score in (
                self.outcome_match,
                self.policy_route_match,
                self.trajectory_match,
                self.resource_bounds_pass,
                self.trace_completeness_pass,
            )
        )
        if self.quality_pass is not expected:
            raise ValueError("Task 2 aggregate quality result is inconsistent")
        return self


def build_task2_pre_upload_quality_result(
    *,
    outcome_match: BinaryQualityScore,
    policy_route_match: BinaryQualityScore,
    trajectory_match: BinaryQualityScore,
    resource_bounds_pass: BinaryQualityScore,
    trace_completeness_pass: BinaryQualityScore,
) -> Task2PreUploadQualityResult:
    """Create the immutable score bundle after deterministic checks have run."""

    scores = (
        outcome_match,
        policy_route_match,
        trajectory_match,
        resource_bounds_pass,
        trace_completeness_pass,
    )
    return Task2PreUploadQualityResult(
        outcome_match=outcome_match,
        policy_route_match=policy_route_match,
        trajectory_match=trajectory_match,
        resource_bounds_pass=resource_bounds_pass,
        trace_completeness_pass=trace_completeness_pass,
        quality_pass=all(score == 1 for score in scores),
    )


def trace_admission_audit_event(record: TraceAdmissionRecord) -> SafeLogEvent:
    """Translate a closed admission decision into the existing local audit schema."""

    try:
        safe = TraceAdmissionRecord.model_validate(
            record.model_dump(mode="python", warnings="none")
        )
    except Exception:
        raise TypeError("trace admission record is invalid") from None
    error_code = (
        cast(ErrorCode, _ADMISSION_ERROR_CODES[safe.reason_code])
        if safe.reason_code is not None
        else None
    )
    return SafeLogEvent(
        occurred_at=safe.occurred_at,
        metadata=SafeEventMetadata(
            correlation_id=f"corr_{safe.attempt_id.hex}",
            component="telemetry",
            action="trace_admission_assessed",
            status="succeeded" if safe.status == "accepted" else "rejected",
            error_code=error_code,
            workflow_version="trace-admission-v1",
        ),
    )


def assess_task2_trace_admission(
    *,
    case_authorized: bool,
    outcome: object,
    spans: object,
    attempt_id: UUID | None = None,
) -> TraceAdmissionRecord:
    """Classify one candidate without copying rejected source data.

    ``case_authorized`` must be supplied by the existing opaque case-capability
    check, never by a caller's synthetic-data declaration.  Authorization is
    checked first so an unknown case always remains local, irrespective of any
    other defect in its candidate objects.

    An object outside the two exact closed model types is treated as a privacy
    violation without inspecting, rendering, or serializing that object.  An
    exact model instance that fails a full round-trip is a schema failure.  Only
    fully revalidated spans reach the generic hierarchy check.
    """

    safe_attempt_id = attempt_id or uuid4()
    if type(case_authorized) is not bool:
        raise TypeError("case authorization result must be boolean")

    if not case_authorized:
        return _rejected_admission(safe_attempt_id, "case_not_authorized")

    if type(outcome) is not IncomeReviewOutcome or type(spans) not in (list, tuple):
        return _rejected_admission(safe_attempt_id, "privacy_violation")

    candidate_spans = spans
    if any(type(span) is not SanitizedTraceSpan for span in candidate_spans):
        return _rejected_admission(safe_attempt_id, "privacy_violation")

    try:
        IncomeReviewOutcome.model_validate(
            outcome.model_dump(mode="python", warnings="none")
        )
        safe_spans = tuple(
            SanitizedTraceSpan.model_validate(
                span.model_dump(mode="python", warnings="none")
            )
            for span in candidate_spans
        )
    except Exception:
        return _rejected_admission(safe_attempt_id, "schema_invalid")

    if not _has_valid_trace_hierarchy(safe_spans):
        return _rejected_admission(safe_attempt_id, "hierarchy_invalid")

    return TraceAdmissionRecord(
        attempt_id=safe_attempt_id,
        status="accepted",
        export_disposition="full_trace",
    )


def _rejected_admission(
    attempt_id: UUID,
    reason_code: TraceAdmissionReasonCode,
) -> TraceAdmissionRecord:
    return TraceAdmissionRecord(
        attempt_id=attempt_id,
        status="rejected",
        reason_code=reason_code,
        export_disposition=(
            "local_only" if reason_code == "case_not_authorized" else "safe_marker"
        ),
    )


def _has_valid_trace_hierarchy(spans: Sequence[SanitizedTraceSpan]) -> bool:
    """Validate only generic tree integrity, never an expected trajectory."""

    if not 1 <= len(spans) <= TASK2_MAX_ADMITTED_SPANS:
        return False
    if len({span.trace_id for span in spans}) != 1:
        return False

    by_id = {span.span_id: span for span in spans}
    if len(by_id) != len(spans):
        return False
    roots = [span for span in spans if span.parent_span_id is None]
    if len(roots) != 1 or roots[0].stage is not TraceStage.FINANCIAL_REVIEW:
        return False

    children: dict[str, list[SanitizedTraceSpan]] = {
        span.span_id: [] for span in spans
    }
    for span in spans:
        if span.parent_span_id is None:
            continue
        parent = by_id.get(span.parent_span_id)
        if parent is None:
            return False
        if span.started_at < parent.started_at or span.ended_at > parent.ended_at:
            return False
        children[parent.span_id].append(span)

    visited: set[str] = set()
    active: set[str] = set()

    def visit(span: SanitizedTraceSpan, *, depth: int) -> bool:
        if depth > TASK2_MAX_ADMITTED_DEPTH:
            return False
        if span.span_id in active or span.span_id in visited:
            return False
        active.add(span.span_id)
        for child in children[span.span_id]:
            if not visit(child, depth=depth + 1):
                return False
        active.remove(span.span_id)
        visited.add(span.span_id)
        return True

    return visit(roots[0], depth=1) and visited == set(by_id)


__all__ = [
    "TASK2_MAX_ADMITTED_DEPTH",
    "TASK2_MAX_ADMITTED_SPANS",
    "Task2PreUploadQualityResult",
    "TraceAdmissionRecord",
    "assess_task2_trace_admission",
    "build_task2_pre_upload_quality_result",
    "trace_admission_audit_event",
]
