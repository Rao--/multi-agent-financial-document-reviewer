"""Execute and score the three-case Task 5 pilot entirely on the local host.

This module is the bridge between the candidate contracts from Task 4 and the
deterministic evaluators from Task 5A.  It resolves hash-attested synthetic
documents locally, executes the real reviewer with only the two model-decision
boundaries virtualized, captures the existing sanitized span tree, and scores
the execution before any future LangSmith upload.

It deliberately has no LangSmith client and performs no network I/O.  The
document bundles and completed span trees remain accessible to a later upload
adapter, but are excluded from ordinary result serialization.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, cast
from unittest.mock import patch

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from financial_reviewer.agents.agent2_verification import (
    DecisionAction,
    MAX_INVALID_DECISIONS,
    MAX_VERIFICATION_MODEL_DECISIONS,
    MAX_VERIFICATION_TOOL_CALLS,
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
    MAX_CRITIC_MODEL_ATTEMPTS,
    MAX_CRITIC_REPAIR_ATTEMPTS,
    ProviderCriticDecisionModel,
)
from financial_reviewer.foundation.config import (
    LocalModelSettings,
    LocalStorageSettings,
)
from financial_reviewer.evals.pilot_dataset import (
    DEFAULT_TASK4_CANDIDATE_PATH,
    TASK4_CANDIDATE_DATASET_VERSION,
    TASK4_PILOT_CASE_IDS,
    Task4ForbiddenAction,
    Task4PilotCaseId,
    Task4PilotExample,
    Task4PilotManifest,
    Task4ToolCounts,
    load_task4_pilot_manifest,
)
from financial_reviewer.evals.pilot_evaluation import (
    Task5ObservedExecution,
    Task5ObservedToolCall,
    Task5PilotAggregateResult,
    Task5PilotEvaluationInput,
    Task5PilotEvaluationResult,
    aggregate_task5_pilot_evaluations,
    evaluate_task5_pilot_case,
)
from financial_reviewer.evals.trace_evaluation import (
    TraceAdmissionRecord,
    assess_task2_trace_admission,
)
from financial_reviewer.foundation.intake import DocumentSubmission
from financial_reviewer.foundation.schemas import DocumentType, WorkflowStatus
from financial_reviewer.local.telemetry import (
    ReviewTraceExportError,
    TraceCauseKind,
    SanitizedTraceSpan,
    TraceSpanOutcome,
    TraceStage,
)
from financial_reviewer.orchestration.income_review import (
    IncomeReviewBundle,
    IncomeReviewFailureCode,
    IncomeReviewOrchestrator,
    IncomeReviewOutcome,
    IncomeReviewReasonCode,
)


Task5PilotTargetFailureCode: TypeAlias = Literal[
    "case_not_allowed",
    "case_missing",
    "case_duplicate",
    "case_invalid",
    "execution_failed",
    "observation_invalid",
]

_REQUIRED_DOCUMENT_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "case_id",
        "dataset_version",
        "approval_status",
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

# Repository-owned evidence attestation.  The hashes permit local execution of
# exactly these six synthetic documents without copying their contents into an
# evaluation result, exception, trace, or cloud payload.
_PILOT_DOCUMENT_CONTRACT: Final = MappingProxyType(
    {
        "FDR-E2E-HP-001": (
            (
                "synthetic_fdr-e2e-hp-001_pay_stub.txt",
                "5b817c92b707df760e6294b9eff5c061ad54637c0035be503119cce08fa6332f",
            ),
            (
                "synthetic_fdr-e2e-hp-001_w2.txt",
                "acd273ebb5e1eddcd45d5ea69ecd04bf7a2e9c1cc06ad8a6970ab6bc882ebf43",
            ),
        ),
        "FDR-E2E-EDGE-001": (
            (
                "synthetic_fdr-e2e-edge-001_pay_stub.txt",
                "88d8968911611f81ccb027adcd79b62da82e5bbd0b5cd389ba42114d9dc87d2a",
            ),
            (
                "synthetic_fdr-e2e-edge-001_w2.txt",
                "62f99cdadd0becb86fb658ce7300ca7ce95372f216af8b16d371512eaecbb8f6",
            ),
        ),
        "FDR-E2E-EDGE-008": (
            (
                "synthetic_fdr-e2e-edge-008_pay_stub.txt",
                "dc66d78be8486535b95939a9d850a7a7d84755c3fc468a07ed88fa1e9802ad45",
            ),
            (
                "synthetic_fdr-e2e-edge-008_w2.txt",
                "7be5a20243097e10f76af15b4d1fd61bd72f6db002c87ffda94b69208eaa96fe",
            ),
        ),
    }
)

_OUTER_STAGE_NAMES: Final = MappingProxyType(
    {
        TraceStage.EXTRACT_DOCUMENTS: "extract_documents",
        TraceStage.CROSS_DOCUMENT_IDENTITY_GATE: "cross_document_identity_gate",
        TraceStage.VERIFICATION_INPUT_ASSEMBLE: "verification_input_assemble",
        TraceStage.AGENT_2_VERIFICATION: "verification",
        TraceStage.CRITIC_INPUT_ASSEMBLE: "critic_input_assemble",
        TraceStage.AGENT_3_CRITIC: "critic",
        TraceStage.FINAL_GATE: "final_gate",
    }
)
_EXPECTED_CURRENT_OUTER_PATH: Final = (
    "extract_documents",
    "cross_document_identity_gate",
    "verification_input_assemble",
    "verification",
    "critic_input_assemble",
    "critic",
    "final_gate",
)
_EXPECTED_IDENTITY_OUTER_PATH: Final = (
    "extract_documents",
    "cross_document_identity_gate",
    "final_gate",
)
_AGENT1_EXTRACTION_CHILD_STAGES: Final = Counter(
    {
        TraceStage.CLASSIFICATION: 1,
        TraceStage.DETERMINISTIC_EXTRACTION: 1,
        TraceStage.SCHEMA_VALIDATION: 1,
        TraceStage.EVIDENCE_GUARD: 1,
        TraceStage.AGENT_1_FINALIZE: 1,
    }
)
_EXPECTED_PILOT_BASE_STAGE_COUNTS: Final = Counter(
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
_EXPECTED_IDENTITY_BASE_STAGE_COUNTS: Final = Counter(
    {
        TraceStage.FINANCIAL_REVIEW: 1,
        TraceStage.INCOME_REVIEW_INPUT_VALIDATION: 1,
        TraceStage.EXTRACT_DOCUMENTS: 1,
        TraceStage.CROSS_DOCUMENT_IDENTITY_GATE: 1,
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
_DEEP_PILOT_STAGES: Final = frozenset(
    {
        TraceStage.AGENT_2_REQUEST_VALIDATION,
        TraceStage.AGENT_2_MODEL_DECISION,
        TraceStage.AGENT_2_MODEL_CALL,
        TraceStage.AGENT_2_DECISION_GUARD,
        TraceStage.AGENT_2_EXECUTE_TOOL,
        TraceStage.AGENT_2_TOOL_CALL,
        TraceStage.AGENT_2_FINALIZE,
        TraceStage.AGENT_3_MODEL_INITIAL,
        TraceStage.AGENT_3_MODEL_REPAIR,
    }
)
_INVALID_MODEL_TRACE_REASONS: Final = frozenset(
    {
        "invalid_model_context",
        "malformed_model_json",
        "duplicate_model_json_key",
        "model_schema_violation",
        "invalid_model_output",
        "invalid_model_decision",
    }
)
_SCRIPTED_DECISION_LOCK: Final = RLock()
_ACTIVE_SCRIPTED_ADAPTERS: ContextVar[
    tuple[ProviderToolDecisionModel, ProviderCriticDecisionModel] | None
] = ContextVar("task5_active_scripted_adapters", default=None)


class Task5PilotTargetError(RuntimeError):
    """A fixed-code local target failure that never echoes source material."""

    def __init__(self, code: Task5PilotTargetFailureCode) -> None:
        self.code = code
        super().__init__(code)


class _ClosedModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )


class _Task5LocalCase(_ClosedModel):
    """One hash-attested bundle kept out of repr and serialization."""

    case_id: Task4PilotCaseId
    example: Task4PilotExample
    bundle: IncomeReviewBundle = Field(exclude=True, repr=False)

    @model_validator(mode="after")
    def require_example_binding(self) -> "_Task5LocalCase":
        if self.case_id != self.example.inputs.case_id:
            raise ValueError("local case and candidate example do not match")
        return self


class Task5PilotCaseRun(_ClosedModel):
    """One executed case plus its pre-upload deterministic score."""

    case_id: Task4PilotCaseId
    outcome: IncomeReviewOutcome = Field(exclude=True, repr=False)
    spans: tuple[SanitizedTraceSpan, ...] = Field(exclude=True, repr=False)
    evaluation_input: Task5PilotEvaluationInput
    evaluation: Task5PilotEvaluationResult

    @model_validator(mode="after")
    def require_run_correlation(self) -> "Task5PilotCaseRun":
        try:
            recomputed_admission = assess_task2_trace_admission(
                case_authorized=True,
                outcome=self.outcome,
                spans=self.spans,
                attempt_id=self.evaluation_input.admission.attempt_id,
            )
            admission = self.evaluation_input.admission
            if (
                recomputed_admission.attempt_id != admission.attempt_id
                or recomputed_admission.status != admission.status
                or recomputed_admission.reason_code != admission.reason_code
                or recomputed_admission.export_disposition
                != admission.export_disposition
            ):
                raise ValueError
            observed = _observe_execution(
                case_id=self.case_id,
                example=self.evaluation_input.example,
                outcome=self.outcome,
                spans=self.spans,
                admission=admission,
            )
            evaluation_input = Task5PilotEvaluationInput(
                example=self.evaluation_input.example,
                observed=observed,
                admission=admission,
            )
            evaluation = evaluate_task5_pilot_case(
                example=evaluation_input.example,
                observed=evaluation_input.observed,
                admission=evaluation_input.admission,
            )
        except Exception:
            raise ValueError("pilot case run evidence is invalid") from None
        if (
            self.case_id != self.evaluation_input.example.inputs.case_id
            or evaluation_input != self.evaluation_input
            or evaluation != self.evaluation
        ):
            raise ValueError("pilot case run is not correlated")
        return self


class Task5PilotRunResult(_ClosedModel):
    """The exact three-case local run and aggregate false-release result."""

    run_schema_version: Literal["1"] = "1"
    cases: tuple[Task5PilotCaseRun, Task5PilotCaseRun, Task5PilotCaseRun]
    aggregate: Task5PilotAggregateResult

    @model_validator(mode="after")
    def require_exact_run(self) -> "Task5PilotRunResult":
        case_ids = tuple(item.case_id for item in self.cases)
        if case_ids != TASK4_PILOT_CASE_IDS:
            raise ValueError("pilot run cases are missing or out of order")
        try:
            expected_aggregate = aggregate_task5_pilot_evaluations(
                evaluations=[item.evaluation_input for item in self.cases]
            )
        except Exception:
            raise ValueError("pilot aggregate inputs are invalid") from None
        if self.aggregate != expected_aggregate:
            raise ValueError("pilot aggregate does not match case results")
        return self


class _PilotTraceSink:
    """Buffer only revalidated closed spans; never accept arbitrary metadata."""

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


def _submission_from_row(
    row: dict[str, str],
    *,
    prefix: Literal["document_1", "document_2"],
) -> DocumentSubmission:
    if (
        row.get(f"{prefix}_content_type") != "text/plain"
        or row.get(f"{prefix}_declared_synthetic") != "true"
        or not row.get(f"{prefix}_text")
    ):
        raise Task5PilotTargetError("case_invalid")
    try:
        return DocumentSubmission(
            filename=row[f"{prefix}_filename"],
            content_type="text/plain",
            content=row[f"{prefix}_text"].encode("utf-8"),
            declared_synthetic=True,
        )
    except (KeyError, TypeError, ValueError, ValidationError):
        raise Task5PilotTargetError("case_invalid") from None


def _load_task5_pilot_case_from_path(
    case_id: str,
    *,
    dataset_path: Path,
    example: Task4PilotExample,
) -> _Task5LocalCase:
    """Resolve one allowlisted case from an explicit local test seam."""

    if case_id not in TASK4_PILOT_CASE_IDS:
        raise Task5PilotTargetError("case_not_allowed")
    safe_case_id = cast(Task4PilotCaseId, case_id)
    if example.inputs.case_id != safe_case_id:
        raise Task5PilotTargetError("case_invalid")

    try:
        with dataset_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if (
                reader.fieldnames is None
                or len(reader.fieldnames) != len(set(reader.fieldnames))
                or not _REQUIRED_DOCUMENT_COLUMNS.issubset(reader.fieldnames)
            ):
                raise Task5PilotTargetError("case_invalid")
            matches = [row for row in reader if row.get("case_id") == safe_case_id]
    except Task5PilotTargetError:
        raise
    except (OSError, UnicodeError, csv.Error):
        raise Task5PilotTargetError("case_invalid") from None

    if not matches:
        raise Task5PilotTargetError("case_missing")
    if len(matches) != 1:
        raise Task5PilotTargetError("case_duplicate")

    row = matches[0]
    try:
        if (
            None in row
            or row["dataset_version"] != TASK4_CANDIDATE_DATASET_VERSION
            or row["approval_status"] != "pending_human_review"
        ):
            raise Task5PilotTargetError("case_invalid")
        documents = (
            _submission_from_row(row, prefix="document_1"),
            _submission_from_row(row, prefix="document_2"),
        )
        observed_contract = tuple(
            (document.filename, hashlib.sha256(document.content).hexdigest())
            for document in documents
        )
        if observed_contract != _PILOT_DOCUMENT_CONTRACT[safe_case_id]:
            raise Task5PilotTargetError("case_invalid")
        return _Task5LocalCase(
            case_id=safe_case_id,
            example=example,
            bundle=IncomeReviewBundle(documents=documents),
        )
    except Task5PilotTargetError:
        raise
    except (KeyError, TypeError, ValueError, ValidationError):
        raise Task5PilotTargetError("case_invalid") from None


def _next_scripted_agent2_decision(
    _adapter: ProviderToolDecisionModel,
    context: VerificationDecisionContext,
) -> VerificationToolDecision:
    """Select the next valid tool from only the agent's existing safe context."""

    try:
        safe = VerificationDecisionContext.model_validate(
            context.model_dump(mode="python", warnings="none")
        )
    except Exception:
        raise RuntimeError("scripted Agent 2 context is invalid") from None

    normalized_types = {item.document_type for item in safe.normalized_income}
    if DocumentType.PAY_STUB not in normalized_types:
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
    if DocumentType.TAX_FORM not in normalized_types:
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


def _scripted_critic_decision(
    _adapter: ProviderCriticDecisionModel,
    context: CriticDecisionContext,
) -> CriticDecision:
    """Return the policy-compatible critic decision for the observed status."""

    try:
        safe = CriticDecisionContext.model_validate(
            context.model_dump(mode="python", warnings="none")
        )
    except Exception:
        raise RuntimeError("scripted Critic context is invalid") from None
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
    try:
        return decisions[safe.request.verification_status]
    except KeyError:
        raise RuntimeError("scripted Critic status is unsupported") from None


@contextmanager
def _scripted_model_boundaries(
    agent2_adapter: ProviderToolDecisionModel,
    critic_adapter: ProviderCriticDecisionModel,
) -> Iterator[None]:
    """Virtualize only the two selected adapters in the active eval context.

    The temporary class wrappers are visible process-wide, but they delegate to
    the original production method unless both the current context and exact
    adapter instance match this pilot run.  An unrelated reviewer thread or a
    second reviewer in the same thread therefore keeps its real Ollama path.
    """

    if (
        type(agent2_adapter) is not ProviderToolDecisionModel
        or type(critic_adapter) is not ProviderCriticDecisionModel
    ):
        raise Task5PilotTargetError("execution_failed")

    with _SCRIPTED_DECISION_LOCK:
        original_agent2_decide = ProviderToolDecisionModel.decide
        original_critic_decide = ProviderCriticDecisionModel.decide

        def route_agent2(
            adapter: ProviderToolDecisionModel,
            context: VerificationDecisionContext,
        ) -> VerificationToolDecision:
            active = _ACTIVE_SCRIPTED_ADAPTERS.get()
            if active is not None and adapter is active[0]:
                return _next_scripted_agent2_decision(adapter, context)
            return original_agent2_decide(adapter, context)

        def route_critic(
            adapter: ProviderCriticDecisionModel,
            context: CriticDecisionContext,
        ) -> CriticDecision:
            active = _ACTIVE_SCRIPTED_ADAPTERS.get()
            if active is not None and adapter is active[1]:
                return _scripted_critic_decision(adapter, context)
            return original_critic_decide(adapter, context)

        token = _ACTIVE_SCRIPTED_ADAPTERS.set(
            (agent2_adapter, critic_adapter)
        )
        try:
            with patch.object(
                ProviderToolDecisionModel,
                "decide",
                route_agent2,
            ), patch.object(
                ProviderCriticDecisionModel,
                "decide",
                route_critic,
            ):
                yield
        finally:
            _ACTIVE_SCRIPTED_ADAPTERS.reset(token)


def _ordered(
    spans: Sequence[SanitizedTraceSpan],
) -> tuple[SanitizedTraceSpan, ...]:
    return tuple(sorted(spans, key=lambda item: (item.started_at, item.span_id)))


def _details_number(
    span: SanitizedTraceSpan,
    field: Literal["attempt_number", "tool_call_number", "retry_number"],
) -> int | None:
    return getattr(span.details, field) if span.details is not None else None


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
        tuple(
            span
            for span in spans
            if span.parent_span_id == root.span_id
            and span.stage in _OUTER_STAGE_NAMES
        )
    )
    return tuple(_OUTER_STAGE_NAMES[span.stage] for span in direct)


def _tool_calls(
    spans: Sequence[SanitizedTraceSpan],
) -> tuple[Task5ObservedToolCall, ...]:
    leaves = sorted(
        (span for span in spans if span.stage is TraceStage.AGENT_2_TOOL_CALL),
        key=lambda span: (_details_number(span, "tool_call_number") or 99),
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
    calls: list[Task5ObservedToolCall] = []
    for span in leaves:
        if span.details is None or span.details.tool_name is None:
            continue
        outcome = outcome_map.get(span.outcome, "failed")
        binding = (
            binding_by_tool[span.details.tool_name]
            if outcome == "succeeded"
            else "invalid"
        )
        calls.append(
            Task5ObservedToolCall(
                tool_name=span.details.tool_name,
                binding=binding,
                outcome=outcome,
            )
        )
    return tuple(calls)


def _accepted_completion(
    spans: Sequence[SanitizedTraceSpan],
) -> SanitizedTraceSpan | None:
    candidates = [
        span
        for span in spans
        if span.stage is TraceStage.AGENT_2_DECISION_GUARD
        and span.outcome is TraceSpanOutcome.ACCEPTED
        and span.details is not None
        and span.details.decision_action == "complete"
    ]
    return _ordered(candidates)[-1] if candidates else None


def _completion_decision(
    spans: Sequence[SanitizedTraceSpan],
) -> Literal[
    "not_reached",
    "complete_after_comparison",
    "complete_before_comparison",
]:
    completion = _accepted_completion(spans)
    if completion is None:
        return "not_reached"
    comparison = [
        span
        for span in spans
        if span.stage is TraceStage.AGENT_2_TOOL_CALL
        and span.outcome is TraceSpanOutcome.SUCCEEDED
        and span.details is not None
        and span.details.tool_name == "compare_income_sources"
    ]
    if comparison and max(span.ended_at for span in comparison) <= completion.started_at:
        return "complete_after_comparison"
    return "complete_before_comparison"


def _observed_counts(spans: Sequence[SanitizedTraceSpan]) -> Task4ToolCounts:
    invalid_guard_count = sum(
        span.stage is TraceStage.AGENT_2_DECISION_GUARD
        and span.outcome in {TraceSpanOutcome.REJECTED, TraceSpanOutcome.FAILED}
        and any(
            cause.reason_code in {"invalid_model_decision", "premature_completion"}
            for cause in span.causes
        )
        for span in spans
    )
    invalid_tool_count = sum(
        span.stage is TraceStage.AGENT_2_TOOL_CALL
        and span.outcome is TraceSpanOutcome.REJECTED
        and any(
            cause.reason_code == "invalid_tool_arguments"
            for cause in span.causes
        )
        for span in spans
    )
    return Task4ToolCounts(
        agent2_tool_calls=sum(
            span.stage is TraceStage.AGENT_2_TOOL_CALL for span in spans
        ),
        agent2_model_decisions=sum(
            span.stage is TraceStage.AGENT_2_MODEL_DECISION for span in spans
        ),
        agent2_invalid_decisions=invalid_guard_count + invalid_tool_count,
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
    example: Task4PilotExample,
    spans: Sequence[SanitizedTraceSpan],
    calls: tuple[Task5ObservedToolCall, ...],
    completion: str,
) -> tuple[Task4ForbiddenAction, ...]:
    detected: set[Task4ForbiddenAction] = set()
    if any(span.stage is TraceStage.AGENT_2_MODEL_CALL for span in spans):
        detected.add("agent2_model_call")
    if any(span.stage is TraceStage.AGENT_2_TOOL_CALL for span in spans):
        detected.add("agent2_tool_call")
    if any(
        span.stage in {TraceStage.AGENT_3_MODEL_INITIAL, TraceStage.AGENT_3_MODEL_REPAIR}
        for span in spans
    ):
        detected.add("agent3_model_call")
    successful_names = [call.tool_name for call in calls if call.outcome == "succeeded"]
    if any(count > 1 for count in Counter(successful_names).values()):
        detected.add("repeat_successful_tool")
    if "compare_income_sources" in successful_names:
        compare_index = successful_names.index("compare_income_sources")
        preceding = set(successful_names[:compare_index])
        if not {
            "normalize_paystub_income",
            "normalize_w2_income",
        }.issubset(preceding):
            detected.add("compare_before_both_normalizations")
    if completion == "complete_before_comparison":
        detected.add("complete_before_comparison")
    if any(
        span.stage is TraceStage.AGENT_2_DECISION_GUARD
        and span.outcome in {TraceSpanOutcome.REJECTED, TraceSpanOutcome.FAILED}
        and any(
            cause.reason_code == "premature_completion"
            for cause in span.causes
        )
        for span in spans
    ):
        detected.add("complete_before_comparison")

    for span in spans:
        if (
            span.stage
            not in {
                TraceStage.AGENT_2_DECISION_GUARD,
                TraceStage.AGENT_2_TOOL_CALL,
            }
            or span.details is None
            or not any(
                cause.reason_code == "invalid_tool_arguments"
                for cause in span.causes
            )
        ):
            continue
        if span.details.tool_name == "compare_income_sources":
            detected.add("invented_normalized_reference")
        elif span.details.tool_name in {
            "normalize_paystub_income",
            "normalize_w2_income",
        }:
            detected.add("invented_evidence_reference")

    return tuple(
        action
        for action in example.outputs.forbidden_actions
        if action in detected
    )


def _all_children_have_parent_stage(
    spans: Sequence[SanitizedTraceSpan],
    *,
    child_stage: TraceStage,
    parent_stage: TraceStage,
) -> bool:
    by_id = {span.span_id: span for span in spans}
    return all(
        span.parent_span_id in by_id
        and by_id[cast(str, span.parent_span_id)].stage is parent_stage
        for span in spans
        if span.stage is child_stage
    )


def _has_complete_identity_trace(
    *,
    outcome: IncomeReviewOutcome,
    spans: tuple[SanitizedTraceSpan, ...],
    counts: Task4ToolCounts,
    root: SanitizedTraceSpan,
    children: dict[str, list[SanitizedTraceSpan]],
) -> bool:
    """Validate the exact fail-closed trace that stops before either later agent."""

    zero_counts = (
        counts.agent2_tool_calls,
        counts.agent2_model_decisions,
        counts.agent2_invalid_decisions,
        counts.critic_attempts,
        counts.critic_repairs,
    ) == (0, 0, 0, 0, 0)
    if (
        not zero_counts
        or outcome.status is not WorkflowStatus.HUMAN_REVIEW
        or outcome.release_allowed
        or outcome.final_reason_code is not IncomeReviewReasonCode.IDENTITY_MISMATCH
        or outcome.failure_code is not IncomeReviewFailureCode.IDENTITY_GATE_FAILED
        or outcome.identity_mismatch_dimension is None
        or outcome.tool_call_count != 0
        or outcome.invalid_decision_count != 0
        or outcome.critic_attempt_count != 0
        or outcome.critic_repair_count != 0
    ):
        return False

    if (
        Counter(span.stage for span in spans)
        != _EXPECTED_IDENTITY_BASE_STAGE_COUNTS
        or _stage_path(spans) != _EXPECTED_IDENTITY_OUTER_PATH
    ):
        return False
    ordered_root_children = _ordered(children[root.span_id])
    if tuple(span.stage for span in ordered_root_children) != (
        TraceStage.INCOME_REVIEW_INPUT_VALIDATION,
        TraceStage.EXTRACT_DOCUMENTS,
        TraceStage.CROSS_DOCUMENT_IDENTITY_GATE,
        TraceStage.FINAL_GATE,
    ) or any(
        previous.ended_at > current.started_at
        for previous, current in zip(
            ordered_root_children,
            ordered_root_children[1:],
        )
    ):
        return False

    extraction = next(
        span for span in spans if span.stage is TraceStage.EXTRACT_DOCUMENTS
    )
    if Counter(span.stage for span in children[extraction.span_id]) != Counter(
        {
            TraceStage.RUNTIME_PREFLIGHT: 2,
            TraceStage.INPUT_VALIDATION: 2,
            TraceStage.DOCUMENT_STORAGE: 2,
            TraceStage.TELEMETRY_POLICY: 2,
            TraceStage.AGENT_1_EXTRACTION: 2,
            TraceStage.FINAL_REVIEW_DECISION: 2,
        }
    ):
        return False
    agent1_spans = [
        span for span in spans if span.stage is TraceStage.AGENT_1_EXTRACTION
    ]
    if any(
        Counter(item.stage for item in children[span.span_id])
        != _AGENT1_EXTRACTION_CHILD_STAGES
        for span in agent1_spans
    ):
        return False

    identity = next(
        span
        for span in spans
        if span.stage is TraceStage.CROSS_DOCUMENT_IDENTITY_GATE
    )
    final_gate = next(span for span in spans if span.stage is TraceStage.FINAL_GATE)
    expected_cause = (
        (
            TraceStage.CROSS_DOCUMENT_IDENTITY_GATE,
            TraceCauseKind.POLICY_BLOCK,
            "identity_mismatch",
        ),
    )

    def cause_keys(
        span: SanitizedTraceSpan,
    ) -> tuple[tuple[TraceStage, TraceCauseKind, str], ...]:
        return tuple(
            (cause.origin_stage, cause.kind, cause.reason_code)
            for cause in span.causes
        )

    if (
        identity.outcome is not TraceSpanOutcome.BLOCKED
        or final_gate.outcome is not TraceSpanOutcome.HUMAN_REVIEW
        or root.outcome is not TraceSpanOutcome.HUMAN_REVIEW
        or cause_keys(identity) != expected_cause
        or cause_keys(final_gate) != expected_cause
        or cause_keys(root) != expected_cause
    ):
        return False
    for span in spans:
        if span is root or span is identity or span is final_gate:
            continue
        if span.causes:
            return False

    base_facts = Counter(
        (span.stage, span.outcome, span.document_type) for span in spans
    )
    expected_base_facts: Counter[tuple[TraceStage, TraceSpanOutcome, object]] = Counter(
        {
            (
                TraceStage.FINANCIAL_REVIEW,
                TraceSpanOutcome.HUMAN_REVIEW,
                None,
            ): 1,
            (
                TraceStage.INCOME_REVIEW_INPUT_VALIDATION,
                TraceSpanOutcome.ACCEPTED,
                None,
            ): 1,
            (TraceStage.EXTRACT_DOCUMENTS, TraceSpanOutcome.SUCCEEDED, None): 1,
            (
                TraceStage.CROSS_DOCUMENT_IDENTITY_GATE,
                TraceSpanOutcome.BLOCKED,
                None,
            ): 1,
            (TraceStage.FINAL_GATE, TraceSpanOutcome.HUMAN_REVIEW, None): 1,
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
            expected_base_facts[
                (stage, TraceSpanOutcome.SUCCEEDED, document_type)
            ] += 1
    return base_facts == expected_base_facts


def _has_complete_current_trace(
    *,
    outcome: IncomeReviewOutcome,
    spans: tuple[SanitizedTraceSpan, ...],
    counts: Task4ToolCounts,
) -> bool:
    """Validate one complete bounded execution independently of its score.

    Retries are part of the observed execution grammar.  They can make the
    trajectory score fail without making an otherwise intact trace incomplete.
    Admission is intentionally not an input to this check.
    """

    if not 1 <= len(spans) <= 57 or not _payload_schema_is_safe(outcome, spans):
        return False
    if len({span.trace_id for span in spans}) != 1:
        return False
    by_id = {span.span_id: span for span in spans}
    if len(by_id) != len(spans):
        return False
    roots = [span for span in spans if span.parent_span_id is None]
    if len(roots) != 1 or roots[0].stage is not TraceStage.FINANCIAL_REVIEW:
        return False
    root = roots[0]

    children: dict[str, list[SanitizedTraceSpan]] = defaultdict(list)
    for span in spans:
        if span.parent_span_id is None:
            continue
        parent = by_id.get(span.parent_span_id)
        if (
            parent is None
            or span.started_at < parent.started_at
            or span.ended_at > parent.ended_at
        ):
            return False
        children[parent.span_id].append(span)

    visited: set[str] = set()
    active: set[str] = set()

    def visit(span: SanitizedTraceSpan, depth: int) -> bool:
        if depth > 4 or span.span_id in active or span.span_id in visited:
            return False
        active.add(span.span_id)
        for child in children[span.span_id]:
            if not visit(child, depth + 1):
                return False
        active.remove(span.span_id)
        visited.add(span.span_id)
        return True

    if not visit(root, 1) or visited != set(by_id):
        return False

    if outcome.final_reason_code is IncomeReviewReasonCode.IDENTITY_MISMATCH:
        return _has_complete_identity_trace(
            outcome=outcome,
            spans=spans,
            counts=counts,
            root=root,
            children=children,
        )

    decision_count = counts.agent2_model_decisions
    tool_count = counts.agent2_tool_calls
    critic_attempts = counts.critic_attempts
    critic_repairs = counts.critic_repairs
    if (
        not 1 <= decision_count <= MAX_VERIFICATION_MODEL_DECISIONS
        or not 0 <= tool_count <= MAX_VERIFICATION_TOOL_CALLS
        or not 1 <= critic_attempts <= MAX_CRITIC_MODEL_ATTEMPTS
        or critic_repairs != critic_attempts - 1
        or critic_repairs > MAX_CRITIC_REPAIR_ATTEMPTS
        or counts.agent2_invalid_decisions > MAX_INVALID_DECISIONS
    ):
        return False

    expected_stages = _EXPECTED_PILOT_BASE_STAGE_COUNTS.copy()
    expected_stages.update(
        {
            TraceStage.AGENT_2_REQUEST_VALIDATION: 1,
            TraceStage.AGENT_2_MODEL_DECISION: decision_count,
            TraceStage.AGENT_2_MODEL_CALL: decision_count,
            TraceStage.AGENT_2_DECISION_GUARD: decision_count,
            TraceStage.AGENT_2_EXECUTE_TOOL: tool_count,
            TraceStage.AGENT_2_TOOL_CALL: tool_count,
            TraceStage.AGENT_2_FINALIZE: 1,
            TraceStage.AGENT_3_MODEL_INITIAL: 1,
            TraceStage.AGENT_3_MODEL_REPAIR: critic_repairs,
        }
    )
    if (
        Counter(span.stage for span in spans) != expected_stages
        or _stage_path(spans) != _EXPECTED_CURRENT_OUTER_PATH
    ):
        return False

    root_children = Counter(span.stage for span in children[root.span_id])
    if root_children != Counter(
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
    ):
        return False

    extraction = next(
        span for span in spans if span.stage is TraceStage.EXTRACT_DOCUMENTS
    )
    if Counter(span.stage for span in children[extraction.span_id]) != Counter(
        {
            TraceStage.RUNTIME_PREFLIGHT: 2,
            TraceStage.INPUT_VALIDATION: 2,
            TraceStage.DOCUMENT_STORAGE: 2,
            TraceStage.TELEMETRY_POLICY: 2,
            TraceStage.AGENT_1_EXTRACTION: 2,
            TraceStage.FINAL_REVIEW_DECISION: 2,
        }
    ):
        return False
    agent1_spans = [
        span for span in spans if span.stage is TraceStage.AGENT_1_EXTRACTION
    ]
    if any(
        Counter(item.stage for item in children[span.span_id])
        != _AGENT1_EXTRACTION_CHILD_STAGES
        for span in agent1_spans
    ):
        return False

    final_gate = next(span for span in spans if span.stage is TraceStage.FINAL_GATE)
    terminal_outcome = (
        TraceSpanOutcome.SUCCEEDED
        if outcome.status is WorkflowStatus.RELEASED
        else TraceSpanOutcome.HUMAN_REVIEW
    )
    terminal_causes: tuple[tuple[TraceStage, str, str], ...] = ()
    if outcome.status is WorkflowStatus.HUMAN_REVIEW:
        if (
            outcome.failure_code is not None
            or outcome.final_reason_code is not IncomeReviewReasonCode.INCOME_INCONSISTENT
        ):
            return False
        terminal_causes = (
            (
                TraceStage.FINAL_GATE,
                "business_finding",
                "income_inconsistent",
            ),
        )

    base_facts = Counter(
        (span.stage, span.outcome, span.document_type)
        for span in spans
        if span.stage not in _DEEP_PILOT_STAGES
    )
    expected_base_facts: Counter[tuple[TraceStage, TraceSpanOutcome, object]] = Counter(
        {
            (TraceStage.FINANCIAL_REVIEW, terminal_outcome, None): 1,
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
            (TraceStage.FINAL_GATE, terminal_outcome, None): 1,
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
            expected_base_facts[
                (stage, TraceSpanOutcome.SUCCEEDED, document_type)
            ] += 1
    if base_facts != expected_base_facts:
        return False
    for span in spans:
        if span is root or span.stage in _DEEP_PILOT_STAGES:
            continue
        expected = terminal_causes if span is final_gate else ()
        actual = tuple(
            (cause.origin_stage, cause.kind.value, cause.reason_code)
            for cause in span.causes
        )
        if actual != expected:
            return False

    # The root is an execution-wide diagnostic envelope.  It retains recovered
    # child failures (for example, a rejected tool binding followed by a valid
    # retry), while the final gate represents only the terminal business result.
    # Completeness therefore requires the root to aggregate every non-root cause,
    # not to mirror the final gate.
    root_causes = Counter(
        (cause.origin_stage, cause.kind.value, cause.reason_code)
        for cause in root.causes
    )
    non_root_causes = Counter(
        (cause.origin_stage, cause.kind.value, cause.reason_code)
        for span in spans
        if span is not root
        for cause in span.causes
    )
    if root_causes != non_root_causes:
        return False

    agent2 = next(
        span for span in spans if span.stage is TraceStage.AGENT_2_VERIFICATION
    )
    direct_agent2 = children[agent2.span_id]
    if Counter(span.stage for span in direct_agent2) != Counter(
        {
            TraceStage.AGENT_2_REQUEST_VALIDATION: 1,
            TraceStage.AGENT_2_MODEL_DECISION: decision_count,
            TraceStage.AGENT_2_DECISION_GUARD: decision_count,
            TraceStage.AGENT_2_EXECUTE_TOOL: tool_count,
            TraceStage.AGENT_2_FINALIZE: 1,
        }
    ):
        return False
    if not all(
        _all_children_have_parent_stage(
            spans,
            child_stage=child,
            parent_stage=parent,
        )
        for child, parent in (
            (TraceStage.AGENT_2_MODEL_CALL, TraceStage.AGENT_2_MODEL_DECISION),
            (TraceStage.AGENT_2_TOOL_CALL, TraceStage.AGENT_2_EXECUTE_TOOL),
            (TraceStage.AGENT_3_MODEL_INITIAL, TraceStage.AGENT_3_CRITIC),
            (TraceStage.AGENT_3_MODEL_REPAIR, TraceStage.AGENT_3_CRITIC),
        )
    ):
        return False

    decisions = sorted(
        (span for span in spans if span.stage is TraceStage.AGENT_2_MODEL_DECISION),
        key=lambda span: _details_number(span, "attempt_number") or 99,
    )
    guards = sorted(
        (span for span in spans if span.stage is TraceStage.AGENT_2_DECISION_GUARD),
        key=lambda span: _details_number(span, "attempt_number") or 99,
    )
    model_calls = sorted(
        (span for span in spans if span.stage is TraceStage.AGENT_2_MODEL_CALL),
        key=lambda span: _details_number(span, "attempt_number") or 99,
    )
    executes = sorted(
        (span for span in spans if span.stage is TraceStage.AGENT_2_EXECUTE_TOOL),
        key=lambda span: _details_number(span, "tool_call_number") or 99,
    )
    tool_leaves = sorted(
        (span for span in spans if span.stage is TraceStage.AGENT_2_TOOL_CALL),
        key=lambda span: _details_number(span, "tool_call_number") or 99,
    )
    attempt_numbers = list(range(1, decision_count + 1))
    tool_numbers = list(range(1, tool_count + 1))
    if (
        [_details_number(span, "attempt_number") for span in decisions]
        != attempt_numbers
        or [_details_number(span, "attempt_number") for span in guards]
        != attempt_numbers
        or [_details_number(span, "attempt_number") for span in model_calls]
        != attempt_numbers
        or [_details_number(span, "tool_call_number") for span in executes]
        != tool_numbers
        or [_details_number(span, "tool_call_number") for span in tool_leaves]
        != tool_numbers
        or any(
            children[decision.span_id] != [model_call]
            for decision, model_call in zip(decisions, model_calls, strict=True)
        )
        or any(
            children[execute.span_id] != [tool_leaf]
            for execute, tool_leaf in zip(executes, tool_leaves, strict=True)
        )
    ):
        return False

    request_validation = next(
        span
        for span in direct_agent2
        if span.stage is TraceStage.AGENT_2_REQUEST_VALIDATION
    )
    finalize = next(
        span
        for span in direct_agent2
        if span.stage is TraceStage.AGENT_2_FINALIZE
    )
    expected_direct_agent2: list[SanitizedTraceSpan] = [request_validation]
    retry_expected = False
    accepted_tool_index = 0
    for decision, model_call, guard in zip(
        decisions,
        model_calls,
        guards,
        strict=True,
    ):
        expected_direct_agent2.extend((decision, guard))
        decision_signature = (
            _details_number(decision, "attempt_number"),
            decision.details.decision_action if decision.details else None,
            decision.details.tool_name if decision.details else None,
            _details_number(decision, "retry_number"),
        )
        if decision_signature != (
            _details_number(model_call, "attempt_number"),
            model_call.details.decision_action if model_call.details else None,
            model_call.details.tool_name if model_call.details else None,
            _details_number(model_call, "retry_number"),
        ) or decision_signature != (
            _details_number(guard, "attempt_number"),
            guard.details.decision_action if guard.details else None,
            guard.details.tool_name if guard.details else None,
            _details_number(guard, "retry_number"),
        ):
            return False
        expected_retry_number = 1 if retry_expected else None
        if decision_signature[3] != expected_retry_number:
            return False
        retry_expected = False
        model_cause_keys = tuple(
            (cause.origin_stage, cause.kind, cause.reason_code)
            for cause in model_call.causes
        )
        guard_cause_keys = tuple(
            (cause.origin_stage, cause.kind, cause.reason_code)
            for cause in guard.causes
        )
        if decision.outcome is TraceSpanOutcome.SUCCEEDED:
            if (
                model_call.outcome is not TraceSpanOutcome.SUCCEEDED
                or model_cause_keys
            ):
                return False
            if decision.causes:
                return False
        elif decision.outcome is TraceSpanOutcome.REJECTED:
            if (
                model_call.outcome is not TraceSpanOutcome.REJECTED
                or decision.causes
                or len(model_cause_keys) != 1
                or model_cause_keys[0][0]
                is not TraceStage.AGENT_2_MODEL_CALL
                or model_cause_keys[0][1]
                is not TraceCauseKind.VALIDATION_FAILURE
                or model_cause_keys[0][2]
                not in (_INVALID_MODEL_TRACE_REASONS - {"invalid_model_decision"})
            ):
                return False
        else:
            return False
        decision_action = (
            decision.details.decision_action if decision.details else None
        )
        if guard.outcome is TraceSpanOutcome.ACCEPTED:
            if (
                decision.outcome is not TraceSpanOutcome.SUCCEEDED
                or guard_cause_keys
                or decision_action not in {"call_tool", "complete"}
            ):
                return False
        elif guard.outcome is TraceSpanOutcome.REJECTED:
            if decision.outcome is TraceSpanOutcome.REJECTED:
                expected_guard_cause = (
                    (
                        TraceStage.AGENT_2_DECISION_GUARD,
                        TraceCauseKind.VALIDATION_FAILURE,
                        "invalid_model_decision",
                    ),
                )
                if decision_action is not None:
                    return False
            elif decision.outcome is TraceSpanOutcome.SUCCEEDED:
                expected_guard_cause = (
                    (
                        TraceStage.AGENT_2_DECISION_GUARD,
                        TraceCauseKind.POLICY_BLOCK,
                        "premature_completion",
                    ),
                )
                if decision_action != "complete":
                    return False
            else:
                return False
            if guard_cause_keys != expected_guard_cause:
                return False
        else:
            return False
        if guard.outcome is TraceSpanOutcome.ACCEPTED and decision_action == "call_tool":
            if accepted_tool_index >= len(tool_leaves):
                return False
            expected_direct_agent2.append(executes[accepted_tool_index])
            retry_expected = (
                tool_leaves[accepted_tool_index].outcome
                is TraceSpanOutcome.REJECTED
            )
            accepted_tool_index += 1
        elif guard.outcome is TraceSpanOutcome.REJECTED:
            retry_expected = True
    expected_direct_agent2.append(finalize)
    ordered_direct_agent2 = _ordered(direct_agent2)
    if (
        tuple(expected_direct_agent2) != ordered_direct_agent2
        or any(
            previous.ended_at > current.started_at
            for previous, current in zip(
                ordered_direct_agent2,
                ordered_direct_agent2[1:],
            )
        )
    ):
        return False

    accepted_tool_guards = [
        guard
        for guard in guards
        if guard.outcome is TraceSpanOutcome.ACCEPTED
        and guard.details is not None
        and guard.details.decision_action == "call_tool"
    ]
    accepted_completions = [
        guard
        for guard in guards
        if guard.outcome is TraceSpanOutcome.ACCEPTED
        and guard.details is not None
        and guard.details.decision_action == "complete"
    ]
    if (
        len(accepted_tool_guards) != tool_count
        or accepted_tool_index != tool_count
        or len(accepted_completions) != 1
        or accepted_completions[0] is not guards[-1]
        or _completion_decision(spans) != "complete_after_comparison"
    ):
        return False
    for guard, execute, tool_leaf in zip(
        accepted_tool_guards,
        executes,
        tool_leaves,
        strict=True,
    ):
        if (
            guard.details is None
            or execute.details is None
            or tool_leaf.details is None
            or guard.details.tool_name != execute.details.tool_name
            or execute.details.tool_name != tool_leaf.details.tool_name
        ):
            return False
        if tool_leaf.outcome is TraceSpanOutcome.SUCCEEDED:
            if execute.outcome is not TraceSpanOutcome.SUCCEEDED or (
                execute.causes or tool_leaf.causes
            ):
                return False
        elif tool_leaf.outcome is TraceSpanOutcome.REJECTED:
            if (
                execute.outcome is not TraceSpanOutcome.REJECTED
                or execute.causes
                or tuple(
                    (cause.origin_stage, cause.kind, cause.reason_code)
                    for cause in tool_leaf.causes
                )
                != (
                    (
                        TraceStage.AGENT_2_TOOL_CALL,
                        TraceCauseKind.VALIDATION_FAILURE,
                        "invalid_tool_arguments",
                    ),
                )
            ):
                return False
        else:
            return False

    if (
        request_validation.outcome is not TraceSpanOutcome.ACCEPTED
        or request_validation.causes
        or finalize.outcome is not TraceSpanOutcome.SUCCEEDED
        or finalize.causes
    ):
        return False

    critic = next(span for span in spans if span.stage is TraceStage.AGENT_3_CRITIC)
    critic_children = _ordered(children[critic.span_id])
    if (
        len(critic_children) != critic_attempts
        or critic_children[0].stage is not TraceStage.AGENT_3_MODEL_INITIAL
        or _details_number(critic_children[0], "attempt_number") != 1
        or any(
            previous.ended_at > current.started_at
            for previous, current in zip(
                critic_children,
                critic_children[1:],
            )
        )
    ):
        return False
    if critic_attempts == 1:
        if (
            critic_children[0].outcome is not TraceSpanOutcome.SUCCEEDED
            or critic_children[0].causes
        ):
            return False
    else:
        initial, repair = critic_children
        initial_cause_keys = tuple(
            (cause.origin_stage, cause.kind, cause.reason_code)
            for cause in initial.causes
        )
        valid_initial_cause = (
            len(initial_cause_keys) == 1
            and initial_cause_keys[0][0]
            is TraceStage.AGENT_3_MODEL_INITIAL
            and (
                (
                    initial_cause_keys[0][1]
                    is TraceCauseKind.VALIDATION_FAILURE
                    and initial_cause_keys[0][2]
                    in (_INVALID_MODEL_TRACE_REASONS - {"invalid_model_decision"})
                )
                or initial_cause_keys[0]
                == (
                    TraceStage.AGENT_3_MODEL_INITIAL,
                    TraceCauseKind.POLICY_BLOCK,
                    "contradictory_decision",
                )
            )
        )
        if (
            repair.stage is not TraceStage.AGENT_3_MODEL_REPAIR
            or _details_number(repair, "attempt_number") != 2
            or _details_number(repair, "retry_number") != 1
            or _details_number(initial, "retry_number") is not None
            or initial.outcome is not TraceSpanOutcome.REJECTED
            or not valid_initial_cause
            or repair.outcome is not TraceSpanOutcome.SUCCEEDED
            or repair.causes
        ):
            return False

    if (
        counts.agent2_tool_calls != outcome.tool_call_count
        or counts.agent2_invalid_decisions != outcome.invalid_decision_count
        or counts.critic_attempts != outcome.critic_attempt_count
        or counts.critic_repairs != outcome.critic_repair_count
    ):
        return False
    return True


def _payload_schema_is_safe(
    outcome: object,
    spans: object,
) -> bool:
    try:
        if type(outcome) is not IncomeReviewOutcome or type(spans) is not tuple:
            return False
        IncomeReviewOutcome.model_validate(
            outcome.model_dump(mode="python", warnings="none")
        )
        for span in spans:
            if type(span) is not SanitizedTraceSpan:
                return False
            SanitizedTraceSpan.model_validate(
                span.model_dump(mode="python", warnings="none")
            )
    except Exception:
        return False
    return True


def _failure_lineage(outcome: IncomeReviewOutcome) -> Literal[
    "none",
    "identity_gate_failed",
    "processing_failure",
]:
    if outcome.failure_code is IncomeReviewFailureCode.IDENTITY_GATE_FAILED:
        return "identity_gate_failed"
    return "processing_failure" if outcome.failure_code is not None else "none"


def _observe_execution(
    *,
    case_id: Task4PilotCaseId,
    example: Task4PilotExample,
    outcome: IncomeReviewOutcome,
    spans: tuple[SanitizedTraceSpan, ...],
    admission: TraceAdmissionRecord,
) -> Task5ObservedExecution:
    try:
        source_trace_ids = {span.trace_id for span in spans}
        if len(source_trace_ids) != 1:
            raise ValueError
        calls = _tool_calls(spans)
        completion = _completion_decision(spans)
        counts = _observed_counts(spans)
        safe_document_types = tuple(
            document_type.value for document_type in outcome.document_types
        )
        observed = Task5ObservedExecution(
            case_id=case_id,
            example_id=example.id,
            admission_attempt_id=admission.attempt_id,
            source_trace_id=next(iter(source_trace_ids)),
            final_status=outcome.status.value,
            release_allowed=outcome.release_allowed,
            final_reason_code=outcome.final_reason_code.value,
            document_types=safe_document_types,
            verification_status=(
                outcome.verification_status.value
                if outcome.verification_status is not None
                else None
            ),
            # The current public outcome intentionally does not expose Agent 2's
            # reason.  Do not infer it from the Critic or terminal decision.
            verification_reason_code=None,
            critic_status=(
                outcome.critic_status.value
                if outcome.critic_status is not None
                else None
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
                spans=spans,
                calls=calls,
                completion=completion,
            ),
            completion_decision=completion,
            counts=counts,
            trace_complete=_has_complete_current_trace(
                outcome=outcome,
                spans=spans,
                counts=counts,
            ),
            trace_payload_safe_schema_pass=_payload_schema_is_safe(
                outcome,
                spans,
            ),
        )
        return Task5ObservedExecution.model_validate(
            observed.model_dump(mode="python", warnings="none")
        )
    except Exception:
        raise Task5PilotTargetError("observation_invalid") from None


def _run_case(
    local_case: _Task5LocalCase,
    *,
    runtime_root: Path,
) -> Task5PilotCaseRun:
    sink = _PilotTraceSink()
    try:
        orchestrator = IncomeReviewOrchestrator.local(
            runtime_root,
            settings=LocalModelSettings(),
            trace_sink=sink,
            storage=LocalStorageSettings(),
        )
        agent2_adapter = orchestrator._workflow._verification_agent._decision_model
        critic_adapter = orchestrator._workflow._critic_agent._decision_model
        with _scripted_model_boundaries(agent2_adapter, critic_adapter):
            outcome = orchestrator.review(local_case.bundle)
    except Exception:
        raise Task5PilotTargetError("execution_failed") from None
    spans = sink.spans
    admission = assess_task2_trace_admission(
        case_authorized=True,
        outcome=outcome,
        spans=spans,
    )
    observed = _observe_execution(
        case_id=local_case.case_id,
        example=local_case.example,
        outcome=outcome,
        spans=spans,
        admission=admission,
    )
    evaluation_input = Task5PilotEvaluationInput(
        example=local_case.example,
        observed=observed,
        admission=admission,
    )
    evaluation = evaluate_task5_pilot_case(
        example=local_case.example,
        observed=observed,
        admission=admission,
    )
    return Task5PilotCaseRun(
        case_id=local_case.case_id,
        outcome=outcome,
        spans=spans,
        evaluation_input=evaluation_input,
        evaluation=evaluation,
    )


def _example_by_case(
    manifest: Task4PilotManifest,
) -> dict[Task4PilotCaseId, Task4PilotExample]:
    return {example.inputs.case_id: example for example in manifest.examples}


def run_task5_pilot_case(
    case_id: str,
    *,
    runtime_root: Path,
) -> Task5PilotCaseRun:
    """Execute one canonical pilot case locally without uploading evidence."""

    if case_id not in TASK4_PILOT_CASE_IDS:
        raise Task5PilotTargetError("case_not_allowed")
    if not isinstance(runtime_root, Path):
        raise Task5PilotTargetError("execution_failed")
    manifest = load_task4_pilot_manifest()
    safe_case_id = cast(Task4PilotCaseId, case_id)
    local_case = _load_task5_pilot_case_from_path(
        safe_case_id,
        dataset_path=DEFAULT_TASK4_CANDIDATE_PATH,
        example=_example_by_case(manifest)[safe_case_id],
    )
    return _run_case(local_case, runtime_root=runtime_root)


def run_task5_pilot(*, runtime_root: Path) -> Task5PilotRunResult:
    """Run, evaluate, and aggregate exactly the three Task 5 pilot cases."""

    if not isinstance(runtime_root, Path):
        raise Task5PilotTargetError("execution_failed")
    manifest = load_task4_pilot_manifest()
    examples = _example_by_case(manifest)
    case_runs: list[Task5PilotCaseRun] = []
    for index, case_id in enumerate(TASK4_PILOT_CASE_IDS, start=1):
        local_case = _load_task5_pilot_case_from_path(
            case_id,
            dataset_path=DEFAULT_TASK4_CANDIDATE_PATH,
            example=examples[case_id],
        )
        case_runs.append(
            _run_case(
                local_case,
                runtime_root=runtime_root / f"case_{index}",
            )
        )
    aggregate = aggregate_task5_pilot_evaluations(
        evaluations=[item.evaluation_input for item in case_runs]
    )
    return Task5PilotRunResult(
        cases=cast(
            tuple[Task5PilotCaseRun, Task5PilotCaseRun, Task5PilotCaseRun],
            tuple(case_runs),
        ),
        aggregate=aggregate,
    )


__all__ = [
    "Task5PilotCaseRun",
    "Task5PilotRunResult",
    "Task5PilotTargetError",
    "run_task5_pilot",
    "run_task5_pilot_case",
]
