"""Admission and pre-upload quality contracts stay closed and network-free."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4, uuid5, NAMESPACE_DNS

import pytest
from pydantic import ValidationError

from financial_reviewer.evals.trace_evaluation import (
    TASK2_MAX_ADMITTED_DEPTH,
    Task2PreUploadQualityResult,
    TraceAdmissionRecord,
    assess_task2_trace_admission,
    build_task2_pre_upload_quality_result,
    trace_admission_audit_event,
)
from financial_reviewer.foundation.schemas import WorkflowStatus
from financial_reviewer.local.telemetry import (
    SanitizedTraceSpan,
    TraceSpanOutcome,
    TraceStage,
)
from financial_reviewer.orchestration.income_review import (
    IncomeReviewFailureCode,
    IncomeReviewOutcome,
    IncomeReviewReasonCode,
)


PRIVACY_SENTINEL = "PRIVATE-DOCUMENT-CONTENT-MUST-NOT-ESCAPE"


def _safe_outcome() -> IncomeReviewOutcome:
    return IncomeReviewOutcome(
        status=WorkflowStatus.HUMAN_REVIEW,
        release_allowed=False,
        final_reason_code=IncomeReviewReasonCode.PROCESSING_FAILURE,
        failure_code=IncomeReviewFailureCode.INTERNAL_FAILURE,
    )


def _safe_tree() -> tuple[SanitizedTraceSpan, ...]:
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)
    root = SanitizedTraceSpan(
        trace_id="1" * 32,
        span_id="2" * 16,
        stage=TraceStage.FINANCIAL_REVIEW,
        outcome=TraceSpanOutcome.HUMAN_REVIEW,
        started_at=started,
        ended_at=started + timedelta(seconds=3),
        duration_ms=3_000,
    )
    child = SanitizedTraceSpan(
        trace_id=root.trace_id,
        span_id="3" * 16,
        parent_span_id=root.span_id,
        stage=TraceStage.FINAL_GATE,
        outcome=TraceSpanOutcome.FAILED,
        started_at=started + timedelta(seconds=1),
        ended_at=started + timedelta(seconds=2),
        duration_ms=1_000,
    )
    return root, child


def test_admission_record_enforces_closed_status_reason_and_export_combinations() -> None:
    attempt_id = uuid4()
    accepted = TraceAdmissionRecord(
        attempt_id=attempt_id,
        status="accepted",
        export_disposition="full_trace",
    )
    rejected = TraceAdmissionRecord(
        attempt_id=attempt_id,
        status="rejected",
        reason_code="privacy_violation",
        export_disposition="safe_marker",
    )
    unauthorized = TraceAdmissionRecord(
        attempt_id=attempt_id,
        status="rejected",
        reason_code="case_not_authorized",
        export_disposition="local_only",
    )

    assert set(accepted.model_dump()) == {
        "record_schema_version",
        "attempt_id",
        "occurred_at",
        "status",
        "reason_code",
        "export_disposition",
    }
    assert rejected.export_disposition == "safe_marker"
    assert unauthorized.export_disposition == "local_only"

    invalid_combinations = (
        {
            "status": "accepted",
            "reason_code": "schema_invalid",
            "export_disposition": "full_trace",
        },
        {
            "status": "rejected",
            "reason_code": "hierarchy_invalid",
            "export_disposition": "local_only",
        },
        {
            "status": "rejected",
            "reason_code": "case_not_authorized",
            "export_disposition": "safe_marker",
        },
    )
    for values in invalid_combinations:
        with pytest.raises(ValidationError):
            TraceAdmissionRecord(attempt_id=attempt_id, **values)

    with pytest.raises(ValidationError):
        TraceAdmissionRecord(
            attempt_id=attempt_id,
            status="accepted",
            export_disposition="full_trace",
            payload=PRIVACY_SENTINEL,
        )
    with pytest.raises(ValidationError):
        TraceAdmissionRecord(
            attempt_id=uuid5(NAMESPACE_DNS, "not-random"),
            status="accepted",
            export_disposition="full_trace",
        )


@pytest.mark.parametrize(
    ("record_values", "expected_status", "expected_error_code"),
    (
        (
            {"status": "accepted", "export_disposition": "full_trace"},
            "succeeded",
            None,
        ),
        (
            {
                "status": "rejected",
                "reason_code": "privacy_violation",
                "export_disposition": "safe_marker",
            },
            "rejected",
            "TRACE_PRIVACY_VIOLATION",
        ),
        (
            {
                "status": "rejected",
                "reason_code": "schema_invalid",
                "export_disposition": "safe_marker",
            },
            "rejected",
            "TRACE_SCHEMA_INVALID",
        ),
        (
            {
                "status": "rejected",
                "reason_code": "hierarchy_invalid",
                "export_disposition": "safe_marker",
            },
            "rejected",
            "TRACE_HIERARCHY_INVALID",
        ),
        (
            {
                "status": "rejected",
                "reason_code": "case_not_authorized",
                "export_disposition": "local_only",
            },
            "rejected",
            "EVALUATION_CASE_NOT_AUTHORIZED",
        ),
    ),
)
def test_trace_admission_audit_event_maps_every_closed_decision(
    record_values: dict[str, object],
    expected_status: str,
    expected_error_code: str | None,
) -> None:
    attempt_id = uuid4()
    occurred_at = datetime(2026, 1, 1, 12, 30, tzinfo=timezone.utc)
    record = TraceAdmissionRecord(
        attempt_id=attempt_id,
        occurred_at=occurred_at,
        **record_values,
    )

    event = trace_admission_audit_event(record)

    assert event.occurred_at == occurred_at
    assert event.metadata.correlation_id == f"corr_{attempt_id.hex}"
    assert UUID(event.metadata.correlation_id.removeprefix("corr_")) == attempt_id
    assert attempt_id.version == 4
    assert event.metadata.component == "telemetry"
    assert event.metadata.action == "trace_admission_assessed"
    assert event.metadata.status == expected_status
    assert event.metadata.error_code == expected_error_code
    assert event.metadata.workflow_version == "trace-admission-v1"
    assert set(event.model_dump()) == {
        "record_schema_version",
        "event_id",
        "occurred_at",
        "metadata",
    }
    assert set(event.metadata.model_dump(exclude_none=True)) == {
        "correlation_id",
        "component",
        "action",
        "status",
        "workflow_version",
    } | ({"error_code"} if expected_error_code is not None else set())


def test_trace_admission_audit_event_revalidates_closed_input_and_drops_source_data() -> None:
    decision = assess_task2_trace_admission(
        case_authorized=True,
        outcome={"prompt": PRIVACY_SENTINEL},
        spans=_safe_tree(),
    )

    event = trace_admission_audit_event(decision)

    assert event.metadata.error_code == "TRACE_PRIVACY_VIOLATION"
    assert PRIVACY_SENTINEL not in event.model_dump_json()

    malformed = TraceAdmissionRecord.model_construct(
        attempt_id=PRIVACY_SENTINEL,
        status="accepted",
        export_disposition="full_trace",
    )
    with pytest.raises(TypeError, match="trace admission record is invalid"):
        trace_admission_audit_event(malformed)


def test_unauthorized_case_is_local_only_and_source_objects_are_not_inspected() -> None:
    class ExplosiveSource:
        def __getattribute__(self, name: str) -> object:
            raise AssertionError("unauthorized source was inspected")

        def __repr__(self) -> str:
            raise AssertionError("unauthorized source was rendered")

    decision = assess_task2_trace_admission(
        case_authorized=False,
        outcome=ExplosiveSource(),
        spans=ExplosiveSource(),
    )

    assert decision.status == "rejected"
    assert decision.reason_code == "case_not_authorized"
    assert decision.export_disposition == "local_only"


def test_unclosed_source_type_is_a_safe_privacy_rejection() -> None:
    decision = assess_task2_trace_admission(
        case_authorized=True,
        outcome={"prompt": PRIVACY_SENTINEL},
        spans=_safe_tree(),
    )

    assert decision.reason_code == "privacy_violation"
    assert decision.export_disposition == "safe_marker"
    assert PRIVACY_SENTINEL not in decision.model_dump_json()


def test_constructed_closed_model_that_fails_round_trip_is_schema_invalid() -> None:
    spans = list(_safe_tree())
    root_values = spans[0].model_dump(mode="python", warnings="none")
    root_values["trace_id"] = PRIVACY_SENTINEL
    spans[0] = SanitizedTraceSpan.model_construct(**root_values)

    decision = assess_task2_trace_admission(
        case_authorized=True,
        outcome=_safe_outcome(),
        spans=tuple(spans),
    )

    assert decision.reason_code == "schema_invalid"
    assert decision.export_disposition == "safe_marker"
    assert PRIVACY_SENTINEL not in decision.model_dump_json()


def test_revalidated_but_broken_parentage_is_hierarchy_invalid() -> None:
    spans = list(_safe_tree())
    child_values = spans[1].model_dump(mode="python", warnings="none")
    child_values["parent_span_id"] = "4" * 16
    spans[1] = SanitizedTraceSpan.model_validate(child_values)

    decision = assess_task2_trace_admission(
        case_authorized=True,
        outcome=_safe_outcome(),
        spans=tuple(spans),
    )

    assert decision.reason_code == "hierarchy_invalid"
    assert decision.export_disposition == "safe_marker"


def test_connected_tree_beyond_projection_depth_is_hierarchy_invalid() -> None:
    """Admission cannot accept a tree that the cloud projection must reject."""

    started = datetime(2026, 1, 1, tzinfo=timezone.utc)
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
        span_id = f"{index + 1:016x}"
        spans.append(
            SanitizedTraceSpan(
                trace_id="1" * 32,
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

    assert len(spans) == TASK2_MAX_ADMITTED_DEPTH + 1
    decision = assess_task2_trace_admission(
        case_authorized=True,
        outcome=_safe_outcome(),
        spans=tuple(spans),
    )

    assert decision.status == "rejected"
    assert decision.reason_code == "hierarchy_invalid"
    assert decision.export_disposition == "safe_marker"


def test_safe_connected_tree_is_admitted_without_an_expected_profile_gate() -> None:
    # This two-span failure tree is intentionally not either of the current
    # exact 28/30/51-span profiles.  Admission checks safety and integrity only;
    # completeness and expected behavior belong to the quality result.
    decision = assess_task2_trace_admission(
        case_authorized=True,
        outcome=_safe_outcome(),
        spans=_safe_tree(),
    )

    assert decision.status == "accepted"
    assert decision.reason_code is None
    assert decision.export_disposition == "full_trace"


def test_task2_quality_result_derives_pass_without_becoming_an_upload_decision() -> None:
    passed = build_task2_pre_upload_quality_result(
        outcome_match=1,
        policy_route_match=1,
        trajectory_match=1,
        resource_bounds_pass=1,
        trace_completeness_pass=1,
    )
    failed = build_task2_pre_upload_quality_result(
        outcome_match=1,
        policy_route_match=1,
        trajectory_match=0,
        resource_bounds_pass=1,
        trace_completeness_pass=1,
    )

    assert passed.quality_pass is True
    assert failed.quality_pass is False
    assert failed.evaluated_before_upload is True
    assert "export_disposition" not in failed.model_dump()

    with pytest.raises(ValidationError):
        Task2PreUploadQualityResult(
            outcome_match=1,
            policy_route_match=1,
            trajectory_match=0,
            resource_bounds_pass=1,
            trace_completeness_pass=1,
            quality_pass=True,
        )
    with pytest.raises(ValidationError):
        Task2PreUploadQualityResult(
            outcome_match=1,
            policy_route_match=1,
            trajectory_match=1,
            resource_bounds_pass=1,
            trace_completeness_pass=1,
            quality_pass=True,
            rationale=PRIVACY_SENTINEL,
        )


@pytest.mark.parametrize(
    "score_name",
    (
        "outcome_match",
        "policy_route_match",
        "trajectory_match",
        "resource_bounds_pass",
        "trace_completeness_pass",
    ),
)
@pytest.mark.parametrize("boolean_score", (False, True))
def test_binary_quality_scores_reject_booleans(
    score_name: str,
    boolean_score: bool,
) -> None:
    scores: dict[str, object] = {
        "outcome_match": 1,
        "policy_route_match": 1,
        "trajectory_match": 1,
        "resource_bounds_pass": 1,
        "trace_completeness_pass": 1,
    }
    scores[score_name] = boolean_score

    with pytest.raises(ValidationError):
        build_task2_pre_upload_quality_result(**scores)
