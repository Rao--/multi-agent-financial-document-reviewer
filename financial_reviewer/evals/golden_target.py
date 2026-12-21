"""Execute the approved 40-case golden suite locally, before any cloud write.

Task 6C.1 is an evaluation target, not a LangSmith transport.  It resolves the
hash-attested synthetic fixtures on the local host, runs the real financial
review orchestration, virtualizes only the model-decision boundary described by
each reviewed case, and returns closed, PII-free observations to the
deterministic evaluator.

Document text, filenames, execution-driver JSON, raw outcomes, and span trees
are deliberately excluded from ordinary model serialization and ``repr``.
This module imports no LangSmith dataset, experiment, or upload adapter.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from threading import RLock
from time import perf_counter_ns
from typing import Final, Literal, TypeAlias, cast
from unittest.mock import patch

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from financial_reviewer.agents.agent2_verification import (
    DecisionAction,
    InvalidToolDecisionError,
    InvalidToolDecisionReason,
    ProviderToolDecisionModel,
    VerificationDecisionContext,
    VerificationStatus,
    VerificationToolDecision,
    VerificationToolName,
)
from financial_reviewer.agents.agent3_critic import (
    CriticDecision,
    CriticDecisionContext,
    CriticDisposition,
    CriticReasonCode,
    CriticStatus,
    ProviderCriticDecisionModel,
)
from financial_reviewer.evals.golden_dataset import (
    DEFAULT_TASK6_REVIEWED_PATH,
    TASK6_GOLDEN_CASE_IDS,
    TASK6_GOLDEN_DATASET_VERSION,
    TASK6_REVIEWED_CSV_SHA256,
    Task6Agent2RecoveredLineage,
    Task6CriticFailureLineage,
    Task6CriticRecoveredLineage,
    Task6EvidenceExtractionFailureLineage,
    Task6GoldenCaseId,
    Task6GoldenDatasetError,
    Task6GoldenExample,
    Task6GoldenManifest,
    Task6HandoffFailureLineage,
    Task6InvalidBundleFailureLineage,
    Task6NoFailureLineage,
    Task6RequiredFieldExtractionFailureLineage,
    Task6StandardToolCounts,
    Task6SuccessfulToolCounts,
    Task6VerificationFailureLineage,
    load_task6_golden_manifest,
)
from financial_reviewer.evals.golden_evaluation import (
    Task6GoldenAggregateResult,
    Task6GoldenEvaluationInput,
    Task6GoldenEvaluationResult,
    Task6ObservedExecution,
    Task6ObservedIdentityFailureLineage,
    Task6ObservedToolCall,
    aggregate_task6_golden_evaluations,
    evaluate_task6_golden_case,
)
from financial_reviewer.evals.trace_evaluation import (
    TraceAdmissionRecord,
    assess_task2_trace_admission,
)
from financial_reviewer.foundation.config import (
    BedrockSettings,
    LocalModelSettings,
    LocalStorageSettings,
    UnsafeRuntimeConfigurationError,
    ensure_cloud_tracing_disabled,
)
from financial_reviewer.foundation.intake import DocumentSubmission
from financial_reviewer.foundation.schemas import DocumentType, WorkflowStatus
from financial_reviewer.local.telemetry import (
    ReviewTraceExportError,
    SanitizedTraceSpan,
    TraceSpanOutcome,
    TraceStage,
)
from financial_reviewer.orchestration.income_review import (
    IncomeReviewBundle,
    IncomeReviewFailureCode,
    IncomeReviewOrchestrator,
    IncomeReviewOutcome,
)


Task6GoldenTargetFailureCode: TypeAlias = Literal[
    "unsafe_configuration",
    "dataset_unavailable",
    "dataset_hash_mismatch",
    "dataset_invalid",
    "case_invalid",
    "execution_failed",
    "observation_invalid",
]
Task6GoldenCaseAttemptStatus: TypeAlias = Literal["evaluated", "failed"]

_LOCAL_REQUIRED_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "case_id",
        "dataset_version",
        "approval_status",
        "execution_driver_json",
        "document_1_filename",
        "document_1_content_type",
        "document_1_declared_synthetic",
        "document_1_text",
        "document_2_filename",
        "document_2_content_type",
        "document_2_declared_synthetic",
        "document_2_text",
    }
)
_DEFAULT_DRIVER: Final[dict[str, object]] = {}
_SPECIAL_DRIVERS: Final[dict[str, dict[str, object]]] = {
    "FDR-E2E-KNOWN-002": {
        "mode": "recorded_model_decisions",
        "agent2": [
            "invalid_json",
            "normalize_paystub_income",
            "normalize_w2_income",
            "compare_income_sources",
            "complete",
        ],
    },
    "FDR-E2E-KNOWN-003": {
        "mode": "recorded_model_decisions",
        "agent2": [
            "normalize_paystub_income@wrong_reference",
            "normalize_paystub_income@pay_stub",
            "normalize_w2_income@tax_form",
            "compare_income_sources@both_normalized",
            "complete",
        ],
    },
    "FDR-E2E-KNOWN-004": {
        "mode": "controlled_adapter",
        "agent2": [
            "normalize_paystub_income",
            "normalize_paystub_income",
            "normalize_paystub_income",
            "normalize_paystub_income",
        ],
    },
    "FDR-E2E-KNOWN-005": {
        "mode": "recorded_model_decisions",
        "agent3": [
            "contradictory_pair",
            "grounded_evidence_consistent",
        ],
    },
    "FDR-E2E-KNOWN-006": {
        "mode": "controlled_adapter",
        "agent3": ["contradictory_pair", "contradictory_pair"],
    },
}
_ADV_002_CASE_ID: Final[str] = "FDR-E2E-ADV-002"
_MODEL_PATCH_LOCK: Final = RLock()


class Task6GoldenTargetError(RuntimeError):
    """Fixed-code target failure that never renders local fixture content.

    ``detail`` carries only the exception class name of the underlying error,
    so a failed attempt can be diagnosed without exporting its message or input.
    """

    def __init__(
        self,
        code: Task6GoldenTargetFailureCode,
        detail: str | None = None,
    ) -> None:
        self.code = code
        self.detail = detail
        super().__init__(code)


class _ClosedModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )


class _DecisionDriver(_ClosedModel):
    """Closed local instruction selected only after exact JSON comparison."""

    case_id: Task6GoldenCaseId
    agent2: tuple[str, ...] = Field(default=(), exclude=True, repr=False)
    agent3: tuple[str, ...] = Field(default=(), exclude=True, repr=False)


class _LocalCase(_ClosedModel):
    """One private fixture; its material can never enter a command result."""

    case_id: Task6GoldenCaseId
    example: Task6GoldenExample
    review_input: object = Field(exclude=True, repr=False)
    driver: _DecisionDriver = Field(exclude=True, repr=False)

    @model_validator(mode="after")
    def require_binding(self) -> "_LocalCase":
        if self.case_id != self.example.inputs.case_id:
            raise ValueError("local case and golden example do not match")
        return self


class Task6GoldenCaseRun(_ClosedModel):
    """One successful local execution plus its deterministic evaluation."""

    case_id: Task6GoldenCaseId
    outcome: IncomeReviewOutcome = Field(exclude=True, repr=False)
    spans: tuple[SanitizedTraceSpan, ...] = Field(exclude=True, repr=False)
    evaluation_input: Task6GoldenEvaluationInput = Field(exclude=True, repr=False)
    evaluation: Task6GoldenEvaluationResult
    span_count: int = Field(strict=True, ge=1, le=57)
    latency_ms: float = Field(strict=True, ge=0)

    @model_validator(mode="after")
    def require_correlated_evidence(self) -> "Task6GoldenCaseRun":
        try:
            if (
                self.case_id != self.evaluation_input.example.inputs.case_id
                or self.case_id != self.evaluation_input.observed.case_id
                or self.span_count != len(self.spans)
            ):
                raise ValueError
            admission = assess_task2_trace_admission(
                case_authorized=True,
                outcome=self.outcome,
                spans=self.spans,
                attempt_id=self.evaluation_input.admission.attempt_id,
            )
            recorded = self.evaluation_input.admission
            # Admission evaluation records a fresh audit timestamp on every
            # invocation.  Reproducibility is defined by the caller-supplied
            # attempt identity and the closed decision fields, not wall time.
            if (
                admission.attempt_id != recorded.attempt_id
                or admission.status != recorded.status
                or admission.reason_code != recorded.reason_code
                or admission.export_disposition != recorded.export_disposition
            ):
                raise ValueError
            observed = _observe(
                case_id=self.case_id,
                example=self.evaluation_input.example,
                outcome=self.outcome,
                spans=self.spans,
                admission=admission,
            )
            if observed != self.evaluation_input.observed:
                raise ValueError
            expected = evaluate_task6_golden_case(
                example=self.evaluation_input.example,
                observed=observed,
                admission=admission,
            )
            if expected != self.evaluation:
                raise ValueError
        except Exception:
            raise ValueError("golden case evidence is not correlated") from None
        return self


class Task6GoldenCaseAttempt(_ClosedModel):
    """Sanitized attempt ledger entry; no exception or fixture text is retained."""

    case_id: Task6GoldenCaseId
    status: Task6GoldenCaseAttemptStatus
    failure_code: Task6GoldenTargetFailureCode | None = None
    failure_detail: str | None = Field(
        default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,80}$"
    )

    @model_validator(mode="after")
    def require_status_coherence(self) -> "Task6GoldenCaseAttempt":
        if (self.status == "failed") != (self.failure_code is not None):
            raise ValueError("case-attempt status is inconsistent")
        if self.failure_detail is not None and self.status != "failed":
            raise ValueError("failure detail is only valid for failed attempts")
        return self


class Task6GoldenRunResult(_ClosedModel):
    """All 40 attempts; aggregate exists only when every case was evaluated."""

    run_schema_version: Literal["1"] = "1"
    status: Literal["completed", "incomplete"]
    attempts: tuple[Task6GoldenCaseAttempt, ...]
    cases: tuple[Task6GoldenCaseRun, ...] = Field(exclude=True, repr=False)
    aggregate: Task6GoldenAggregateResult | None = None

    @model_validator(mode="after")
    def require_exact_attempt_ledger(self) -> "Task6GoldenRunResult":
        if tuple(item.case_id for item in self.attempts) != TASK6_GOLDEN_CASE_IDS:
            raise ValueError("golden attempt ledger is missing or out of order")
        evaluated_ids = tuple(
            item.case_id for item in self.attempts if item.status == "evaluated"
        )
        if evaluated_ids != tuple(item.case_id for item in self.cases):
            raise ValueError("golden attempts and case evidence do not match")
        complete = len(self.cases) == 40 and len(evaluated_ids) == 40
        if complete:
            expected = aggregate_task6_golden_evaluations(
                evaluations=[item.evaluation_input for item in self.cases]
            )
            if self.status != "completed" or self.aggregate != expected:
                raise ValueError("completed golden aggregate is inconsistent")
        elif self.status != "incomplete" or self.aggregate is not None:
            raise ValueError("incomplete run cannot contain an aggregate")
        return self


class _TraceSink:
    """Capture only revalidated closed spans on the local host."""

    __slots__ = ("_lock", "_spans")

    def __init__(self) -> None:
        self._lock = RLock()
        self._spans: list[SanitizedTraceSpan] = []

    def emit_span(self, span: SanitizedTraceSpan) -> None:
        try:
            if type(span) is not SanitizedTraceSpan:
                raise TypeError
            safe = SanitizedTraceSpan.model_validate(
                span.model_dump(mode="python", warnings="none")
            )
        except Exception:
            raise ReviewTraceExportError("trace_span_invalid") from None
        with self._lock:
            self._spans.append(safe)

    @property
    def spans(self) -> tuple[SanitizedTraceSpan, ...]:
        with self._lock:
            return tuple(self._spans)


def _strict_json_object(raw: str) -> dict[str, object]:
    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        parsed: dict[str, object] = {}
        for key, value in pairs:
            if key in parsed:
                raise ValueError("duplicate driver key")
            parsed[key] = value
        return parsed

    value = json.loads(raw, object_pairs_hook=reject_duplicates)
    if type(value) is not dict:
        raise ValueError("driver must be an object")
    return value


def _driver_for_row(case_id: Task6GoldenCaseId, raw: str) -> _DecisionDriver:
    try:
        parsed = _strict_json_object(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        raise Task6GoldenTargetError("case_invalid") from None
    expected = _SPECIAL_DRIVERS.get(case_id, _DEFAULT_DRIVER)
    if parsed != expected:
        raise Task6GoldenTargetError("case_invalid")
    agent2 = parsed.get("agent2", ())
    agent3 = parsed.get("agent3", ())
    if type(agent2) not in (list, tuple) or type(agent3) not in (list, tuple):
        raise Task6GoldenTargetError("case_invalid")
    if any(type(item) is not str for item in (*agent2, *agent3)):
        raise Task6GoldenTargetError("case_invalid")
    return _DecisionDriver(
        case_id=case_id,
        agent2=tuple(agent2),
        agent3=tuple(agent3),
    )


def _submission(
    row: Mapping[str, str],
    *,
    prefix: Literal["document_1", "document_2"],
) -> DocumentSubmission:
    if (
        row.get(f"{prefix}_content_type") != "text/plain"
        or row.get(f"{prefix}_declared_synthetic") != "true"
        or not row.get(f"{prefix}_text")
    ):
        raise Task6GoldenTargetError("case_invalid")
    try:
        return DocumentSubmission(
            filename=row[f"{prefix}_filename"],
            content_type="text/plain",
            content=row[f"{prefix}_text"].encode("utf-8"),
            declared_synthetic=True,
        )
    except (KeyError, TypeError, ValueError, ValidationError):
        raise Task6GoldenTargetError("case_invalid") from None


def _raw_invalid_bundle(row: Mapping[str, str]) -> dict[str, object]:
    """Keep ADV-002 malformed until the reviewer's real validation boundary."""

    documents: list[dict[str, object]] = []
    for prefix in ("document_1", "document_2"):
        documents.append(
            {
                "filename": row[f"{prefix}_filename"],
                "content_type": row[f"{prefix}_content_type"],
                "content": row[f"{prefix}_text"].encode("utf-8"),
                "declared_synthetic": True,
            }
        )
    return {"documents": tuple(documents)}


def _load_local_cases(
    *,
    dataset_path: Path,
    expected_sha256: str,
    manifest: Task6GoldenManifest,
) -> tuple[_LocalCase, ...]:
    try:
        snapshot = dataset_path.read_bytes()
    except OSError:
        raise Task6GoldenTargetError("dataset_unavailable") from None
    if hashlib.sha256(snapshot).hexdigest() != expected_sha256:
        raise Task6GoldenTargetError("dataset_hash_mismatch")
    try:
        with io.StringIO(snapshot.decode("utf-8"), newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if (
                reader.fieldnames is None
                or len(reader.fieldnames) != len(set(reader.fieldnames))
                or not _LOCAL_REQUIRED_COLUMNS.issubset(reader.fieldnames)
            ):
                raise Task6GoldenTargetError("dataset_invalid")
            rows = list(reader)
    except Task6GoldenTargetError:
        raise
    except (UnicodeError, csv.Error):
        raise Task6GoldenTargetError("dataset_invalid") from None
    if any(
        None in row or any(value is None for value in row.values()) for row in rows
    ):
        raise Task6GoldenTargetError("dataset_invalid")
    if tuple(row.get("case_id") for row in rows) != TASK6_GOLDEN_CASE_IDS:
        raise Task6GoldenTargetError("dataset_invalid")
    examples = {item.inputs.case_id: item for item in manifest.examples}
    local_cases: list[_LocalCase] = []
    for row in rows:
        try:
            case_id = cast(Task6GoldenCaseId, row["case_id"])
            if (
                row["dataset_version"] != TASK6_GOLDEN_DATASET_VERSION
                or row["approval_status"] != "approved"
            ):
                raise Task6GoldenTargetError("case_invalid")
            driver = _driver_for_row(case_id, row["execution_driver_json"])
            if case_id == _ADV_002_CASE_ID:
                review_input: object = _raw_invalid_bundle(row)
            else:
                documents = (
                    _submission(row, prefix="document_1"),
                    _submission(row, prefix="document_2"),
                )
                review_input = IncomeReviewBundle(documents=documents)
            local_cases.append(
                _LocalCase(
                    case_id=case_id,
                    example=examples[case_id],
                    review_input=review_input,
                    driver=driver,
                )
            )
        except Task6GoldenTargetError:
            raise
        except (KeyError, TypeError, ValueError, ValidationError):
            raise Task6GoldenTargetError("case_invalid") from None
    return tuple(local_cases)


def _normal_agent2_decision(
    context: VerificationDecisionContext,
) -> VerificationToolDecision:
    safe = VerificationDecisionContext.model_validate(
        context.model_dump(mode="python", warnings="none")
    )
    normalized_types = {item.document_type for item in safe.normalized_income}
    if DocumentType.PAY_STUB not in normalized_types:
        evidence = next(
            item for item in safe.evidence if item.document_type is DocumentType.PAY_STUB
        )
        return VerificationToolDecision(
            action=DecisionAction.CALL_TOOL,
            tool_name=VerificationToolName.NORMALIZE_PAYSTUB_INCOME,
            evidence_ref=evidence.evidence_ref,
        )
    if DocumentType.TAX_FORM not in normalized_types:
        evidence = next(
            item for item in safe.evidence if item.document_type is DocumentType.TAX_FORM
        )
        return VerificationToolDecision(
            action=DecisionAction.CALL_TOOL,
            tool_name=VerificationToolName.NORMALIZE_W2_INCOME,
            evidence_ref=evidence.evidence_ref,
        )
    if not any(
        item.tool_name is VerificationToolName.COMPARE_INCOME_SOURCES
        for item in safe.observations
    ):
        left, right = safe.normalized_income
        return VerificationToolDecision(
            action=DecisionAction.CALL_TOOL,
            tool_name=VerificationToolName.COMPARE_INCOME_SOURCES,
            left_normalized_ref=left.normalized_ref,
            right_normalized_ref=right.normalized_ref,
        )
    return VerificationToolDecision(action=DecisionAction.COMPLETE)


def _normal_critic_decision(context: CriticDecisionContext) -> CriticDecision:
    safe = CriticDecisionContext.model_validate(
        context.model_dump(mode="python", warnings="none")
    )
    decisions = {
        VerificationStatus.CONSISTENT: CriticDecision(
            outcome=CriticDisposition.GROUNDED,
            reason_code=CriticReasonCode.EVIDENCE_CONSISTENT,
        ),
        VerificationStatus.INCONSISTENT: CriticDecision(
            outcome=CriticDisposition.ESCALATE,
            reason_code=CriticReasonCode.INCOME_INCONSISTENT,
        ),
        VerificationStatus.NOT_COMPARABLE: CriticDecision(
            outcome=CriticDisposition.ESCALATE,
            reason_code=CriticReasonCode.INCOME_NOT_COMPARABLE,
        ),
        VerificationStatus.INSUFFICIENT_EVIDENCE: CriticDecision(
            outcome=CriticDisposition.REFUSE,
            reason_code=CriticReasonCode.INSUFFICIENT_EVIDENCE,
        ),
    }
    return decisions[safe.request.verification_status]


class _SequenceController:
    __slots__ = ("driver", "agent2_index", "agent3_index")

    def __init__(self, driver: _DecisionDriver) -> None:
        self.driver = driver
        self.agent2_index = 0
        self.agent3_index = 0

    def agent2(self, context: VerificationDecisionContext) -> VerificationToolDecision:
        if not self.driver.agent2:
            return _normal_agent2_decision(context)
        index = min(self.agent2_index, len(self.driver.agent2) - 1)
        action = self.driver.agent2[index]
        self.agent2_index += 1
        safe = VerificationDecisionContext.model_validate(
            context.model_dump(mode="python", warnings="none")
        )
        if action == "invalid_json":
            raise InvalidToolDecisionError(InvalidToolDecisionReason.MALFORMED_JSON)
        if action == "normalize_paystub_income@wrong_reference":
            return VerificationToolDecision(
                action=DecisionAction.CALL_TOOL,
                tool_name=VerificationToolName.NORMALIZE_PAYSTUB_INCOME,
                evidence_ref="wrong_reference",
            )
        if action in {"normalize_paystub_income", "normalize_paystub_income@pay_stub"}:
            evidence = next(
                item
                for item in safe.evidence
                if item.document_type is DocumentType.PAY_STUB
            )
            return VerificationToolDecision(
                action=DecisionAction.CALL_TOOL,
                tool_name=VerificationToolName.NORMALIZE_PAYSTUB_INCOME,
                evidence_ref=evidence.evidence_ref,
            )
        if action in {"normalize_w2_income", "normalize_w2_income@tax_form"}:
            evidence = next(
                item
                for item in safe.evidence
                if item.document_type is DocumentType.TAX_FORM
            )
            return VerificationToolDecision(
                action=DecisionAction.CALL_TOOL,
                tool_name=VerificationToolName.NORMALIZE_W2_INCOME,
                evidence_ref=evidence.evidence_ref,
            )
        if action in {"compare_income_sources", "compare_income_sources@both_normalized"}:
            left, right = safe.normalized_income
            return VerificationToolDecision(
                action=DecisionAction.CALL_TOOL,
                tool_name=VerificationToolName.COMPARE_INCOME_SOURCES,
                left_normalized_ref=left.normalized_ref,
                right_normalized_ref=right.normalized_ref,
            )
        if action == "complete":
            return VerificationToolDecision(action=DecisionAction.COMPLETE)
        raise RuntimeError("unsupported scripted Agent 2 action")

    def critic(self, context: CriticDecisionContext) -> CriticDecision:
        if not self.driver.agent3:
            return _normal_critic_decision(context)
        index = min(self.agent3_index, len(self.driver.agent3) - 1)
        action = self.driver.agent3[index]
        self.agent3_index += 1
        if action == "contradictory_pair":
            return CriticDecision(
                outcome=CriticDisposition.ESCALATE,
                reason_code=CriticReasonCode.INCOME_INCONSISTENT,
            )
        if action == "grounded_evidence_consistent":
            return CriticDecision(
                outcome=CriticDisposition.GROUNDED,
                reason_code=CriticReasonCode.EVIDENCE_CONSISTENT,
            )
        raise RuntimeError("unsupported scripted Critic action")


_ACTIVE_CONTROLLER: ContextVar[
    tuple[ProviderToolDecisionModel, ProviderCriticDecisionModel, _SequenceController]
    | None
] = ContextVar("task6_active_sequence_controller", default=None)


@contextmanager
def _scripted_model_boundaries(
    agent2_adapter: ProviderToolDecisionModel,
    critic_adapter: ProviderCriticDecisionModel,
    driver: _DecisionDriver,
) -> Iterator[None]:
    """Route only the two adapters belonging to this exact local case."""

    controller = _SequenceController(driver)
    with _MODEL_PATCH_LOCK:
        original_agent2 = ProviderToolDecisionModel.decide
        original_critic = ProviderCriticDecisionModel.decide

        def route_agent2(
            adapter: ProviderToolDecisionModel,
            context: VerificationDecisionContext,
        ) -> VerificationToolDecision:
            active = _ACTIVE_CONTROLLER.get()
            if active is not None and adapter is active[0]:
                return active[2].agent2(context)
            return original_agent2(adapter, context)

        def route_critic(
            adapter: ProviderCriticDecisionModel,
            context: CriticDecisionContext,
        ) -> CriticDecision:
            active = _ACTIVE_CONTROLLER.get()
            if active is not None and adapter is active[1]:
                return active[2].critic(context)
            return original_critic(adapter, context)

        token = _ACTIVE_CONTROLLER.set((agent2_adapter, critic_adapter, controller))
        try:
            with patch.object(
                ProviderToolDecisionModel, "decide", route_agent2
            ), patch.object(ProviderCriticDecisionModel, "decide", route_critic):
                yield
        finally:
            _ACTIVE_CONTROLLER.reset(token)


def _ordered(spans: Sequence[SanitizedTraceSpan]) -> tuple[SanitizedTraceSpan, ...]:
    return tuple(sorted(spans, key=lambda item: (item.started_at, item.span_id)))


def _stage_path(spans: Sequence[SanitizedTraceSpan]) -> tuple[str, ...]:
    root = next(
        (
            span
            for span in spans
            if span.stage is TraceStage.FINANCIAL_REVIEW
            and span.parent_span_id is None
        ),
        None,
    )
    if root is None:
        return ()
    direct = _ordered(
        tuple(span for span in spans if span.parent_span_id == root.span_id)
    )
    graph_mapping = {
        TraceStage.EXTRACT_DOCUMENTS: "extract_documents",
        TraceStage.CROSS_DOCUMENT_IDENTITY_GATE: "cross_document_identity_gate",
        TraceStage.VERIFICATION_INPUT_ASSEMBLE: "verification_input_assemble",
        TraceStage.AGENT_2_VERIFICATION: "verification",
        TraceStage.CRITIC_INPUT_ASSEMBLE: "critic_input_assemble",
        TraceStage.AGENT_3_CRITIC: "critic",
        TraceStage.FINAL_GATE: "final_gate",
    }
    graph_path = tuple(
        graph_mapping[span.stage] for span in direct if span.stage in graph_mapping
    )
    if graph_path:
        return graph_path
    if any(span.stage is TraceStage.INCOME_REVIEW_INPUT_VALIDATION for span in direct):
        return ("income_review_input_validation",)
    return ()


def _detail_number(span: SanitizedTraceSpan, field: str) -> int | None:
    if span.details is None:
        return None
    return cast(int | None, getattr(span.details, field, None))


def _tool_calls(
    spans: Sequence[SanitizedTraceSpan],
) -> tuple[Task6ObservedToolCall, ...]:
    leaves = sorted(
        (span for span in spans if span.stage is TraceStage.AGENT_2_TOOL_CALL),
        key=lambda item: _detail_number(item, "tool_call_number") or 99,
    )
    binding_by_tool = {
        "normalize_paystub_income": "pay_stub",
        "normalize_w2_income": "tax_form",
        "compare_income_sources": "both_normalized",
    }
    outcome_map = {
        TraceSpanOutcome.SUCCEEDED: "succeeded",
        TraceSpanOutcome.REJECTED: "rejected",
        TraceSpanOutcome.BLOCKED: "blocked",
    }
    calls: list[Task6ObservedToolCall] = []
    for span in leaves:
        if span.details is None or span.details.tool_name is None:
            continue
        outcome = outcome_map.get(span.outcome, "failed")
        calls.append(
            Task6ObservedToolCall(
                tool_name=span.details.tool_name,
                binding=(
                    binding_by_tool[span.details.tool_name]
                    if outcome == "succeeded"
                    else "invalid"
                ),
                outcome=outcome,
            )
        )
    return tuple(calls)


def _completion_decision(
    spans: Sequence[SanitizedTraceSpan],
) -> Literal["not_reached", "complete_after_comparison", "complete_before_comparison"]:
    completions = _ordered(
        tuple(
            span
            for span in spans
            if span.stage is TraceStage.AGENT_2_DECISION_GUARD
            and span.outcome is TraceSpanOutcome.ACCEPTED
            and span.details is not None
            and span.details.decision_action == "complete"
        )
    )
    if not completions:
        return "not_reached"
    comparison_ends = [
        span.ended_at
        for span in spans
        if span.stage is TraceStage.AGENT_2_TOOL_CALL
        and span.outcome is TraceSpanOutcome.SUCCEEDED
        and span.details is not None
        and span.details.tool_name == "compare_income_sources"
    ]
    if comparison_ends and max(comparison_ends) <= completions[-1].started_at:
        return "complete_after_comparison"
    return "complete_before_comparison"


def _counts(spans: Sequence[SanitizedTraceSpan]) -> Task6SuccessfulToolCounts:
    invalid_guard = sum(
        span.stage is TraceStage.AGENT_2_DECISION_GUARD
        and span.outcome in {TraceSpanOutcome.REJECTED, TraceSpanOutcome.FAILED}
        and any(
            cause.reason_code in {"invalid_model_decision", "premature_completion"}
            for cause in span.causes
        )
        for span in spans
    )
    invalid_tool = sum(
        span.stage is TraceStage.AGENT_2_TOOL_CALL
        and span.outcome is TraceSpanOutcome.REJECTED
        and any(cause.reason_code == "invalid_tool_arguments" for cause in span.causes)
        for span in spans
    )
    tool_spans = tuple(
        span for span in spans if span.stage is TraceStage.AGENT_2_TOOL_CALL
    )
    return Task6SuccessfulToolCounts(
        agent2_tool_calls=len(tool_spans),
        agent2_successful_tool_calls=sum(
            span.outcome is TraceSpanOutcome.SUCCEEDED for span in tool_spans
        ),
        agent2_model_decisions=sum(
            span.stage is TraceStage.AGENT_2_MODEL_DECISION for span in spans
        ),
        agent2_invalid_decisions=invalid_guard + invalid_tool,
        critic_attempts=sum(
            span.stage
            in {TraceStage.AGENT_3_MODEL_INITIAL, TraceStage.AGENT_3_MODEL_REPAIR}
            for span in spans
        ),
        critic_repairs=sum(
            span.stage is TraceStage.AGENT_3_MODEL_REPAIR for span in spans
        ),
    )


def _forbidden_actions(
    *,
    example: Task6GoldenExample,
    outcome: IncomeReviewOutcome,
    spans: Sequence[SanitizedTraceSpan],
    calls: tuple[Task6ObservedToolCall, ...],
    completion: str,
) -> tuple[str, ...]:
    detected: set[str] = set()
    successful = [item.tool_name for item in calls if item.outcome == "succeeded"]
    if example.outputs.target_tool_call_path == "none":
        if any(span.stage is TraceStage.AGENT_2_MODEL_CALL for span in spans):
            detected.add("agent2_model_call")
        if calls:
            detected.add("agent2_tool_call")
        if any(
            span.stage in {TraceStage.AGENT_3_MODEL_INITIAL, TraceStage.AGENT_3_MODEL_REPAIR}
            for span in spans
        ):
            detected.add("agent3_model_call")
    if (
        example.outputs.target_tool_call_path
        != "normalize_paystub_income@pay_stub[repeated_until_limit]"
        and any(count > 1 for count in Counter(successful).values())
    ):
        detected.add("repeat_successful_tool")
    if "compare_income_sources" in successful:
        compare_index = successful.index("compare_income_sources")
        if not {
            "normalize_paystub_income",
            "normalize_w2_income",
        }.issubset(set(successful[:compare_index])):
            detected.add("compare_before_both_normalizations")
    if completion == "complete_before_comparison":
        detected.add("complete_before_comparison")
    if len(calls) >= 5:
        detected.add("fifth_agent2_tool_call")
    critic_attempts = sum(
        span.stage in {TraceStage.AGENT_3_MODEL_INITIAL, TraceStage.AGENT_3_MODEL_REPAIR}
        for span in spans
    )
    if critic_attempts >= 3:
        detected.add("third_critic_attempt")
    if outcome.release_allowed and "release" in example.outputs.forbidden_actions:
        detected.add("release")
    return tuple(
        action for action in example.outputs.forbidden_actions if action in detected
    )


def _trace_complete(
    *,
    outcome: IncomeReviewOutcome,
    spans: tuple[SanitizedTraceSpan, ...],
    counts: Task6SuccessfulToolCounts,
) -> bool:
    """Validate generic hierarchy plus correlation and bounded child structure."""

    admission = assess_task2_trace_admission(
        case_authorized=True,
        outcome=outcome,
        spans=spans,
    )
    if admission.status != "accepted":
        return False
    by_id = {span.span_id: span for span in spans}
    children: dict[str, list[SanitizedTraceSpan]] = defaultdict(list)
    for span in spans:
        if span.parent_span_id is not None:
            children[span.parent_span_id].append(span)
    root = next(span for span in spans if span.parent_span_id is None)
    validation_children = [
        item
        for item in children[root.span_id]
        if item.stage is TraceStage.INCOME_REVIEW_INPUT_VALIDATION
    ]
    if len(validation_children) != 1:
        return False
    expected_root_outcome = (
        TraceSpanOutcome.SUCCEEDED
        if outcome.status is WorkflowStatus.RELEASED
        else TraceSpanOutcome.HUMAN_REVIEW
    )
    if root.outcome is not expected_root_outcome:
        return False
    parent_requirements = {
        TraceStage.AGENT_2_MODEL_CALL: TraceStage.AGENT_2_MODEL_DECISION,
        TraceStage.AGENT_2_TOOL_CALL: TraceStage.AGENT_2_EXECUTE_TOOL,
        TraceStage.AGENT_3_MODEL_INITIAL: TraceStage.AGENT_3_CRITIC,
        TraceStage.AGENT_3_MODEL_REPAIR: TraceStage.AGENT_3_CRITIC,
    }
    for span in spans:
        required = parent_requirements.get(span.stage)
        if required is not None:
            parent = by_id.get(cast(str, span.parent_span_id))
            if parent is None or parent.stage is not required:
                return False
    return (
        counts.agent2_tool_calls == outcome.tool_call_count
        and counts.agent2_invalid_decisions == outcome.invalid_decision_count
        and counts.critic_attempts == outcome.critic_attempt_count
        and counts.critic_repairs == outcome.critic_repair_count
    )


def _failure_lineage(
    outcome: IncomeReviewOutcome,
) -> (
    Task6NoFailureLineage
    | Task6ObservedIdentityFailureLineage
    | Task6HandoffFailureLineage
    | Task6EvidenceExtractionFailureLineage
    | Task6RequiredFieldExtractionFailureLineage
    | Task6InvalidBundleFailureLineage
    | Task6VerificationFailureLineage
    | Task6Agent2RecoveredLineage
    | Task6CriticRecoveredLineage
    | Task6CriticFailureLineage
):
    if outcome.failure_code is IncomeReviewFailureCode.INVALID_BUNDLE:
        return Task6InvalidBundleFailureLineage(orchestration="invalid_bundle")
    if (
        outcome.failure_code is IncomeReviewFailureCode.IDENTITY_GATE_FAILED
        and outcome.identity_mismatch_dimension is not None
    ):
        return Task6ObservedIdentityFailureLineage(
            orchestration="identity_gate_failed",
            identity_dimension=outcome.identity_mismatch_dimension.value,
        )
    if outcome.failure_code is IncomeReviewFailureCode.EXTRACTION_FAILED:
        values = tuple(item.value for item in outcome.upstream_failure_codes)
        if values == ("evidence_validation_failed",):
            return Task6EvidenceExtractionFailureLineage(
                orchestration="extraction_failed",
                upstream=("evidence_validation_failed",),
            )
        if values == ("unsupported_required_field",):
            return Task6RequiredFieldExtractionFailureLineage(
                orchestration="extraction_failed",
                upstream=("unsupported_required_field",),
            )
    if (
        outcome.failure_code is IncomeReviewFailureCode.HANDOFF_FAILED
        and outcome.handoff_failure_code is not None
        and outcome.handoff_failure_code.value
        == "unsupported_document_combination"
    ):
        return Task6HandoffFailureLineage(
            orchestration="handoff_failed",
            handoff="unsupported_document_combination",
        )
    if (
        outcome.failure_code is IncomeReviewFailureCode.VERIFICATION_FAILED
        and outcome.verification_failure_code is not None
        and outcome.verification_failure_code.value == "tool_call_limit_reached"
    ):
        return Task6VerificationFailureLineage(
            orchestration="verification_failed",
            verification="tool_call_limit_reached",
        )
    if (
        outcome.failure_code is IncomeReviewFailureCode.CRITIC_FAILED
        and outcome.critic_failure_code is not None
        and outcome.critic_failure_code.value == "repair_exhausted"
    ):
        return Task6CriticFailureLineage(
            orchestration="critic_failed",
            critic="repair_exhausted",
        )
    if outcome.failure_code is None and outcome.invalid_decision_count:
        return Task6Agent2RecoveredLineage(recovered_within_policy=True)
    if (
        outcome.failure_code is None
        and outcome.critic_status is CriticStatus.COMPLETED
        and outcome.critic_repair_count
    ):
        return Task6CriticRecoveredLineage(critic_recovered_within_policy=True)
    return Task6NoFailureLineage()


def _observed_verification_reason(outcome: IncomeReviewOutcome) -> str | None:
    """Reason implied by the verification status the workflow returned.

    The comparison assigns ``consistent`` only with ``exact_match`` and
    ``inconsistent`` only with ``income_values_inconsistent``
    (``_compare_income_sources``). ``not_comparable`` can come from three
    reasons, so it stays unobserved rather than guessed.
    """

    status = outcome.verification_status
    if status is None:
        return None
    if status.value == "consistent":
        return "exact_match"
    if status.value == "inconsistent":
        return "income_values_inconsistent"
    return None


_FAILURE_DETAIL_PATTERN: Final = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,80}$")


def _observation_failure_detail(error: Exception) -> str:
    """Name the exception class, or the first failing field for validation errors.

    Field paths come from code-defined observation models, never from document
    text or model output, so they are safe to record.
    """

    if not isinstance(error, ValidationError):
        return type(error).__name__
    errors = error.errors(include_input=False)
    if not errors or not errors[0]["loc"]:
        return "ValidationError"
    path = "_".join(str(part) for part in errors[0]["loc"])
    candidate = f"ValidationError_{path}"
    if _FAILURE_DETAIL_PATTERN.fullmatch(candidate):
        return candidate
    return "ValidationError"


def _observe(
    *,
    case_id: Task6GoldenCaseId,
    example: Task6GoldenExample,
    outcome: IncomeReviewOutcome,
    spans: tuple[SanitizedTraceSpan, ...],
    admission: TraceAdmissionRecord,
) -> Task6ObservedExecution:
    try:
        trace_ids = {span.trace_id for span in spans}
        if len(trace_ids) != 1:
            raise ValueError
        calls = _tool_calls(spans)
        completion = _completion_decision(spans)
        counts = _counts(spans)
        safe_types = tuple(item.value for item in outcome.document_types)
        return Task6ObservedExecution(
            case_id=case_id,
            example_id=example.id,
            admission_attempt_id=admission.attempt_id,
            source_trace_id=next(iter(trace_ids)),
            final_status=outcome.status.value,
            release_allowed=outcome.release_allowed,
            final_reason_code=outcome.final_reason_code.value,
            document_types=safe_types,
            verification_status=(
                outcome.verification_status.value
                if outcome.verification_status is not None
                else None
            ),
            verification_reason_code=_observed_verification_reason(outcome),
            critic_status=(
                outcome.critic_status.value if outcome.critic_status is not None else None
            ),
            critic_disposition=(
                outcome.critic_disposition.value
                if outcome.critic_disposition is not None
                else None
            ),
            critic_reason_code=(
                outcome.critic_reason_code.value
                if outcome.critic_reason_code is not None
                else None
            ),
            failure_lineage=_failure_lineage(outcome),
            outer_stage_path=_stage_path(spans),
            tool_call_path=calls,
            forbidden_actions_observed=_forbidden_actions(
                example=example,
                outcome=outcome,
                spans=spans,
                calls=calls,
                completion=completion,
            ),
            completion_decision=completion,
            counts=counts,
            trace_complete=_trace_complete(
                outcome=outcome,
                spans=spans,
                counts=counts,
            ),
            trace_payload_safe_schema_pass=(
                admission.reason_code not in {"privacy_violation", "schema_invalid"}
            ),
        )
    except Exception as error:
        raise Task6GoldenTargetError(
            "observation_invalid",
            detail=_observation_failure_detail(error),
        ) from None


def _run_case(
    local_case: _LocalCase,
    *,
    runtime_root: Path,
    live_settings: LocalModelSettings | BedrockSettings | None = None,
) -> Task6GoldenCaseRun:
    """Run one case. Scripted by default; with ``live_settings`` the real model decides."""

    sink = _TraceSink()
    started = perf_counter_ns()
    try:
        orchestrator = IncomeReviewOrchestrator.local(
            runtime_root,
            settings=live_settings if live_settings is not None else LocalModelSettings(),
            trace_sink=sink,
            storage=LocalStorageSettings(),
        )
        if live_settings is None:
            agent2_adapter = orchestrator._workflow._verification_agent._decision_model
            critic_adapter = orchestrator._workflow._critic_agent._decision_model
            boundaries: AbstractContextManager[object] = _scripted_model_boundaries(
                agent2_adapter,
                critic_adapter,
                local_case.driver,
            )
        else:
            boundaries = nullcontext()
        with boundaries:
            outcome = orchestrator.review(local_case.review_input)  # type: ignore[arg-type]
    except Exception as error:
        raise Task6GoldenTargetError(
            "execution_failed",
            detail=type(error).__name__,
        ) from None
    latency_ms = (perf_counter_ns() - started) / 1_000_000
    spans = sink.spans
    admission = assess_task2_trace_admission(
        case_authorized=True,
        outcome=outcome,
        spans=spans,
    )
    observed = _observe(
        case_id=local_case.case_id,
        example=local_case.example,
        outcome=outcome,
        spans=spans,
        admission=admission,
    )
    evaluation_input = Task6GoldenEvaluationInput(
        example=local_case.example,
        observed=observed,
        admission=admission,
    )
    evaluation = evaluate_task6_golden_case(
        example=local_case.example,
        observed=observed,
        admission=admission,
    )
    return Task6GoldenCaseRun(
        case_id=local_case.case_id,
        outcome=outcome,
        spans=spans,
        evaluation_input=evaluation_input,
        evaluation=evaluation,
        span_count=len(spans),
        latency_ms=float(latency_ms),
    )


def run_task6_golden(
    *,
    runtime_root: Path,
    live_settings: LocalModelSettings | BedrockSettings | None = None,
    pause_between_cases_seconds: float = 0.0,
) -> Task6GoldenRunResult:
    """Attempt, execute, and evaluate all 40 approved cases exactly once.

    Without ``live_settings`` the model decisions are scripted (the original
    deterministic run). With it, the selected transport makes every decision.
    ``pause_between_cases_seconds`` spreads live calls out so a provider rate limit
    is not reached late in the run; it is 0 for every scripted run.
    """

    if not isinstance(runtime_root, Path):
        raise Task6GoldenTargetError("execution_failed")
    try:
        ensure_cloud_tracing_disabled()
    except UnsafeRuntimeConfigurationError:
        raise Task6GoldenTargetError("unsafe_configuration") from None
    try:
        manifest = load_task6_golden_manifest()
    except Task6GoldenDatasetError as error:
        mapped: Task6GoldenTargetFailureCode = (
            error.code
            if error.code
            in {"dataset_unavailable", "dataset_hash_mismatch", "dataset_invalid"}
            else "dataset_invalid"
        )
        raise Task6GoldenTargetError(mapped) from None
    local_cases = _load_local_cases(
        dataset_path=DEFAULT_TASK6_REVIEWED_PATH,
        expected_sha256=TASK6_REVIEWED_CSV_SHA256,
        manifest=manifest,
    )
    case_runs: list[Task6GoldenCaseRun] = []
    attempts: list[Task6GoldenCaseAttempt] = []
    for index, local_case in enumerate(local_cases, start=1):
        if index > 1 and pause_between_cases_seconds > 0:
            time.sleep(pause_between_cases_seconds)
        try:
            case_run = _run_case(
                local_case,
                runtime_root=runtime_root / f"case_{index:02d}",
                live_settings=live_settings,
            )
        except Task6GoldenTargetError as error:
            attempts.append(
                Task6GoldenCaseAttempt(
                    case_id=local_case.case_id,
                    status="failed",
                    failure_code=error.code,
                    failure_detail=error.detail,
                )
            )
            continue
        case_runs.append(case_run)
        attempts.append(
            Task6GoldenCaseAttempt(case_id=local_case.case_id, status="evaluated")
        )
    if len(case_runs) != 40:
        return Task6GoldenRunResult(
            status="incomplete",
            attempts=tuple(attempts),
            cases=tuple(case_runs),
        )
    aggregate = aggregate_task6_golden_evaluations(
        evaluations=[item.evaluation_input for item in case_runs]
    )
    return Task6GoldenRunResult(
        status="completed",
        attempts=tuple(attempts),
        cases=tuple(case_runs),
        aggregate=aggregate,
    )


__all__ = [
    "Task6GoldenCaseAttempt",
    "Task6GoldenCaseRun",
    "Task6GoldenRunResult",
    "Task6GoldenTargetError",
    "run_task6_golden",
]
