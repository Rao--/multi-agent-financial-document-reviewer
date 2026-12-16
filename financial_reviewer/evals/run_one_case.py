"""Run and export only the Task 2 ``FDR-E2E-HP-001`` trace smoke."""

from __future__ import annotations

import io
import warnings
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from financial_reviewer.agents.agent2_verification import (
    VerificationFailureCode,
    VerificationStatus,
)
from financial_reviewer.agents.agent3_critic import (
    CriticDisposition,
    CriticFailureCode,
    CriticReasonCode,
    CriticStatus,
)
from financial_reviewer.evals.case_loader import (
    TASK2_CASE_ID,
    Task2CaseLoadError,
    _is_task2_export_permit,
    load_task2_case,
)
from financial_reviewer.evals.langsmith_runtime import (
    LangSmithEvalConfigurationError,
    LangSmithEvalSettings,
    load_langsmith_eval_settings,
)
from financial_reviewer.evals.langsmith_trace import (
    BufferedSanitizedTraceSink,
    Task2AdmissionMarkerReceipt,
    Task2TraceError,
    _upload_task2_admission_marker,
    _upload_task2_trace,
    evaluate_task2_trace_before_upload,
)
from financial_reviewer.evals.trace_evaluation import (
    Task2PreUploadQualityResult,
    TraceAdmissionRecord,
    assess_task2_trace_admission,
    trace_admission_audit_event,
)
from financial_reviewer.foundation.config import (
    LocalModelSettings,
    LocalStorageSettings,
)
from financial_reviewer.foundation.handoffs import (
    CriticHandoffFailureCode,
    VerificationHandoffFailureCode,
)
from financial_reviewer.foundation.schemas import FailureCode, WorkflowStatus
from financial_reviewer.local.observability import LocalJsonlAuditStore
from financial_reviewer.orchestration.income_review import (
    IncomeReviewFailureCode,
    IncomeReviewOrchestrator,
    IncomeReviewOutcome,
    IncomeReviewReasonCode,
)


DEFAULT_TRACE_ADMISSION_AUDIT_PATH: Final[Path] = (
    Path(__file__).resolve().parents[2]
    / ".local"
    / "evals"
    / "trace-admission"
    / "events.jsonl"
)


Task2RunStatus = Literal[
    "uploaded",
    "configuration_missing",
    "configuration_invalid",
    "case_not_allowed",
    "case_missing",
    "case_duplicate",
    "case_invalid",
    "review_failed",
    "review_not_expected",
    "trace_invalid",
    "admission_audit_failed",
    "upload_failed",
    "verification_failed",
]


class Task2RunResult(BaseModel):
    """Closed command result containing no document, SDK, or model text."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        use_enum_values=True,
    )

    status: Task2RunStatus
    exit_code: Literal[0, 2, 3, 4]
    case_id: Literal["FDR-E2E-HP-001"] = TASK2_CASE_ID
    project_name: Literal["financial-reviewer-week4-evals"] = (
        "financial-reviewer-week4-evals"
    )
    local_review_status: WorkflowStatus | None = None
    release_allowed: bool | None = None
    final_reason_code: IncomeReviewReasonCode | None = None
    failure_code: IncomeReviewFailureCode | None = None
    upstream_failure_codes: tuple[FailureCode, ...] = ()
    handoff_failure_code: VerificationHandoffFailureCode | None = None
    verification_status: VerificationStatus | None = None
    verification_failure_code: VerificationFailureCode | None = None
    critic_handoff_failure_code: CriticHandoffFailureCode | None = None
    critic_status: CriticStatus | None = None
    critic_disposition: CriticDisposition | None = None
    critic_reason_code: CriticReasonCode | None = None
    critic_failure_code: CriticFailureCode | None = None
    tool_call_count: int = 0
    invalid_decision_count: int = 0
    critic_attempt_count: int = 0
    critic_repair_count: int = 0
    span_count: int = 0
    verified_run_count: int = 0
    trace_id: UUID | None = None
    root_run_id: UUID | None = None
    trace_url: str | None = None
    admission: TraceAdmissionRecord | None = None
    admission_audit_sequence: int = Field(default=0, ge=0)
    quality: Task2PreUploadQualityResult | None = None
    admission_marker_trace_id: UUID | None = None
    admission_marker_trace_url: str | None = None
    admission_marker_verified_run_count: Literal[0, 1] = 0


def _exit_code(status: Task2RunStatus) -> Literal[0, 2, 3, 4]:
    if status == "uploaded":
        return 0
    if status in {
        "configuration_missing",
        "configuration_invalid",
        "case_not_allowed",
        "case_missing",
        "case_duplicate",
        "case_invalid",
    }:
        return 2
    if status in {"review_failed", "review_not_expected", "trace_invalid"}:
        return 3
    return 4


def _result(
    status: Task2RunStatus,
    *,
    outcome: IncomeReviewOutcome | None = None,
    span_count: int = 0,
    verified_run_count: int = 0,
    trace_id: UUID | None = None,
    root_run_id: UUID | None = None,
    trace_url: str | None = None,
    admission: TraceAdmissionRecord | None = None,
    admission_audit_sequence: int = 0,
    quality: Task2PreUploadQualityResult | None = None,
    admission_marker_receipt: Task2AdmissionMarkerReceipt | None = None,
) -> Task2RunResult:
    return Task2RunResult(
        status=status,
        exit_code=_exit_code(status),
        local_review_status=outcome.status if outcome is not None else None,
        release_allowed=outcome.release_allowed if outcome is not None else None,
        final_reason_code=(
            outcome.final_reason_code if outcome is not None else None
        ),
        failure_code=outcome.failure_code if outcome is not None else None,
        upstream_failure_codes=(
            outcome.upstream_failure_codes if outcome is not None else ()
        ),
        handoff_failure_code=(
            outcome.handoff_failure_code if outcome is not None else None
        ),
        verification_status=(
            outcome.verification_status if outcome is not None else None
        ),
        verification_failure_code=(
            outcome.verification_failure_code if outcome is not None else None
        ),
        critic_handoff_failure_code=(
            outcome.critic_handoff_failure_code if outcome is not None else None
        ),
        critic_status=outcome.critic_status if outcome is not None else None,
        critic_disposition=(
            outcome.critic_disposition if outcome is not None else None
        ),
        critic_reason_code=(
            outcome.critic_reason_code if outcome is not None else None
        ),
        critic_failure_code=(
            outcome.critic_failure_code if outcome is not None else None
        ),
        tool_call_count=outcome.tool_call_count if outcome is not None else 0,
        invalid_decision_count=(
            outcome.invalid_decision_count if outcome is not None else 0
        ),
        critic_attempt_count=(
            outcome.critic_attempt_count if outcome is not None else 0
        ),
        critic_repair_count=(
            outcome.critic_repair_count if outcome is not None else 0
        ),
        span_count=span_count,
        verified_run_count=verified_run_count,
        trace_id=trace_id,
        root_run_id=root_run_id,
        trace_url=trace_url,
        admission=admission,
        admission_audit_sequence=admission_audit_sequence,
        quality=quality,
        admission_marker_trace_id=(
            admission_marker_receipt.trace_id
            if admission_marker_receipt is not None
            else None
        ),
        admission_marker_trace_url=(
            admission_marker_receipt.trace_url
            if admission_marker_receipt is not None
            else None
        ),
        admission_marker_verified_run_count=(
            admission_marker_receipt.verified_run_count
            if admission_marker_receipt is not None
            else 0
        ),
    )


def _persist_trace_admission(
    admission: TraceAdmissionRecord,
    *,
    audit_path: Path,
) -> int:
    """Durably append one closed admission decision before any cloud action."""

    store = LocalJsonlAuditStore(audit_path)
    return store.append_event(trace_admission_audit_event(admission)).sequence


def _local_only_case_rejection(
    *,
    status: Task2RunStatus,
    audit_path: Path,
) -> Task2RunResult:
    """Audit a case that never obtained the canonical export capability."""

    admission = assess_task2_trace_admission(
        case_authorized=False,
        outcome=None,
        spans=None,
    )
    try:
        sequence = _persist_trace_admission(admission, audit_path=audit_path)
    except Exception:
        return _result("admission_audit_failed", admission=admission)
    return _result(
        status,
        admission=admission,
        admission_audit_sequence=sequence,
    )


def _rejected_admission_result(
    *,
    status: Task2RunStatus,
    settings: LangSmithEvalSettings,
    case_permit: object,
    admission: TraceAdmissionRecord,
    admission_audit_sequence: int,
    outcome: IncomeReviewOutcome | None,
    span_count: int,
) -> Task2RunResult:
    """Upload only a fresh safe marker for one authorized rejected candidate."""

    try:
        receipt = _upload_task2_admission_marker(
            settings=settings,
            case_permit=case_permit,
            admission=admission,
        )
    except Task2TraceError as exc:
        return _result(
            exc.code,
            outcome=outcome,
            span_count=span_count,
            admission=admission,
            admission_audit_sequence=admission_audit_sequence,
        )
    except Exception:
        return _result(
            "upload_failed",
            outcome=outcome,
            span_count=span_count,
            admission=admission,
            admission_audit_sequence=admission_audit_sequence,
        )
    return _result(
        status,
        outcome=outcome,
        span_count=span_count,
        admission=admission,
        admission_audit_sequence=admission_audit_sequence,
        admission_marker_receipt=receipt,
    )


def run_task2_one_case(
    environ: Mapping[str, str] | None = None,
    *,
    admission_audit_path: Path | None = None,
) -> Task2RunResult:
    """Review, admit, audit, evaluate, upload, and read back one safe trace."""

    audit_path = admission_audit_path or DEFAULT_TRACE_ADMISSION_AUDIT_PATH

    try:
        langsmith_settings = load_langsmith_eval_settings(environ)
        local_settings = LocalModelSettings.from_environment(environ)
    except LangSmithEvalConfigurationError as exc:
        return _result(exc.code)
    except Exception:
        return _result("configuration_invalid")

    try:
        evaluation_case = load_task2_case()
    except Task2CaseLoadError as exc:
        return _local_only_case_rejection(
            status=exc.code,
            audit_path=audit_path,
        )

    try:
        case_permit = evaluation_case.trace_export_permit
    except Exception:
        return _local_only_case_rejection(
            status="case_not_allowed",
            audit_path=audit_path,
        )

    if not _is_task2_export_permit(case_permit):
        return _local_only_case_rejection(
            status="case_not_allowed",
            audit_path=audit_path,
        )

    sink = BufferedSanitizedTraceSink()
    outcome: IncomeReviewOutcome | None = None
    try:
        with TemporaryDirectory(prefix="financial-reviewer-task2-") as runtime_root:
            orchestrator = IncomeReviewOrchestrator.local(
                Path(runtime_root),
                settings=local_settings,
                trace_sink=sink,
                storage=LocalStorageSettings(),
            )
            outcome = orchestrator.review(evaluation_case.bundle)
    except Exception:
        admission = TraceAdmissionRecord(
            status="rejected",
            reason_code="schema_invalid",
            export_disposition="safe_marker",
        )
        try:
            sequence = _persist_trace_admission(admission, audit_path=audit_path)
        except Exception:
            return _result(
                "admission_audit_failed",
                span_count=len(sink.spans),
                admission=admission,
            )
        return _rejected_admission_result(
            status="review_failed",
            settings=langsmith_settings,
            case_permit=case_permit,
            admission=admission,
            admission_audit_sequence=sequence,
            outcome=None,
            span_count=len(sink.spans),
        )

    spans = sink.spans
    admission = assess_task2_trace_admission(
        case_authorized=True,
        outcome=outcome,
        spans=spans,
    )
    try:
        sequence = _persist_trace_admission(admission, audit_path=audit_path)
    except Exception:
        return _result(
            "admission_audit_failed",
            outcome=outcome,
            span_count=len(spans),
            admission=admission,
        )

    if admission.status == "rejected":
        return _rejected_admission_result(
            status="trace_invalid",
            settings=langsmith_settings,
            case_permit=case_permit,
            admission=admission,
            admission_audit_sequence=sequence,
            outcome=outcome,
            span_count=len(spans),
        )

    try:
        quality = evaluate_task2_trace_before_upload(
            outcome=outcome,
            spans=spans,
        )
    except Task2TraceError:
        return _result(
            "trace_invalid",
            outcome=outcome,
            span_count=len(spans),
            admission=admission,
            admission_audit_sequence=sequence,
        )
    except Exception:
        return _result(
            "trace_invalid",
            outcome=outcome,
            span_count=len(spans),
            admission=admission,
            admission_audit_sequence=sequence,
        )

    try:
        receipt = _upload_task2_trace(
            settings=langsmith_settings,
            case_permit=case_permit,
            outcome=outcome,
            spans=spans,
            admission=admission,
            quality=quality,
        )
    except Task2TraceError as exc:
        return _result(
            exc.code,
            outcome=outcome,
            span_count=len(spans),
            admission=admission,
            admission_audit_sequence=sequence,
            quality=quality,
        )
    except Exception:
        return _result(
            "upload_failed",
            outcome=outcome,
            span_count=len(spans),
            admission=admission,
            admission_audit_sequence=sequence,
            quality=quality,
        )

    return _result(
        "uploaded",
        outcome=outcome,
        span_count=receipt.span_count,
        verified_run_count=receipt.verified_run_count,
        trace_id=receipt.trace_id,
        root_run_id=receipt.root_run_id,
        trace_url=receipt.trace_url,
        admission=admission,
        admission_audit_sequence=sequence,
        quality=quality,
    )


def main() -> int:
    """Print exactly one sanitized JSON result and no third-party diagnostics."""

    suppressed_stdout = io.StringIO()
    suppressed_stderr = io.StringIO()
    with warnings.catch_warnings(), redirect_stdout(
        suppressed_stdout
    ), redirect_stderr(suppressed_stderr):
        warnings.simplefilter("ignore")
        try:
            result = run_task2_one_case()
        except Exception:
            result = _result("review_failed")
    print(result.model_dump_json(exclude_none=True))
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_TRACE_ADMISSION_AUDIT_PATH",
    "Task2RunResult",
    "main",
    "run_task2_one_case",
]
