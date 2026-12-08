"""Score one sanitized pilot execution against its local candidate contract.

This module is the deterministic assertion kernel for Task 5.  It does not
load documents, run the reviewer, call a model, construct a LangSmith client,
or upload telemetry.  A later target adapter owns converting an executed
review and its admitted span tree into ``Task5ObservedExecution``.

The separation is deliberate: trace admission answers whether evidence may be
exported, while these evaluators answer whether the financial reviewer behaved
as the candidate dataset expected.  A zero quality score never suppresses an
otherwise exportable trace.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Annotated, Literal, Self, TypeAlias
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from financial_reviewer.evals.pilot_dataset import (
    TASK4_PILOT_CASE_IDS,
    Task4ComparisonTrajectory,
    Task4ExpectedStage,
    Task4ForbiddenAction,
    Task4NoToolTrajectory,
    Task4PilotCaseId,
    Task4PilotExample,
    Task4ToolCounts,
    Task4ToolName,
)
from financial_reviewer.evals.trace_evaluation import TraceAdmissionRecord


TASK5_PILOT_EVALUATOR_VERSION = "week4-pilot-deterministic-v1"

BinaryEvaluationScore = Annotated[int, Field(strict=True, ge=0, le=1)]
Task5EvaluationFailureCode: TypeAlias = Literal[
    "input_invalid",
    "case_mismatch",
    "admission_mismatch",
    "admission_duplicate",
    "trace_duplicate",
    "case_not_authorized",
    "pilot_incomplete",
    "case_duplicate",
]
Task5ObservedFinalReason: TypeAlias = Literal[
    "consistent_income_grounded",
    "identity_mismatch",
    "income_inconsistent",
    "income_not_comparable",
    "insufficient_evidence",
    "processing_failure",
]
Task5ObservedVerificationStatus: TypeAlias = Literal[
    "consistent",
    "inconsistent",
    "not_comparable",
    "insufficient_evidence",
    "failed",
]
Task5ObservedVerificationReason: TypeAlias = Literal[
    "exact_match",
    "income_values_inconsistent",
    "income_basis_not_comparable",
    "income_period_not_comparable",
    "unsupported_document_combination",
]
Task5ObservedCriticDisposition: TypeAlias = Literal[
    "grounded",
    "refuse",
    "escalate",
]
Task5ObservedCriticReason: TypeAlias = Literal[
    "evidence_consistent",
    "income_inconsistent",
    "income_not_comparable",
    "insufficient_evidence",
]
Task5ObservedFailureLineage: TypeAlias = Literal[
    "none",
    "identity_gate_failed",
    "processing_failure",
]
Task5VerificationReasonAssessment: TypeAlias = Literal[
    "matched",
    "mismatched",
    "not_applicable",
    "not_observable",
]


class Task5PilotEvaluationError(RuntimeError):
    """Fail with a fixed safe code rather than rendering source objects."""

    def __init__(self, code: Task5EvaluationFailureCode) -> None:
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


class Task5ObservedExecution(_ClosedModel):
    """PII-free facts extracted from one completed local reviewer execution.

    ``verification_reason_code`` is optional because the current public
    ``IncomeReviewOutcome`` does not independently expose Agent 2's reason.
    When absent, the result explicitly reports ``not_observable`` instead of
    pretending that field was evaluated.

    ``trace_complete`` and ``trace_payload_safe_schema_pass`` are outputs of the
    local trace-tree and projection validators.  They are facts about the
    evidence, not caller-selected quality scores.
    """

    observation_schema_version: Literal["1"] = "1"
    case_id: Task4PilotCaseId
    example_id: UUID
    admission_attempt_id: UUID
    # Random operational identifier from the sanitized root span.  It binds an
    # evaluation to one exact execution without exposing a business identifier.
    source_trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    final_status: Literal["released", "human_review"]
    release_allowed: bool
    final_reason_code: Task5ObservedFinalReason
    document_types: Annotated[
        tuple[Literal["pay_stub", "tax_form"], ...],
        Field(max_length=2),
    ] = ()
    verification_status: Task5ObservedVerificationStatus | None = None
    verification_reason_code: Task5ObservedVerificationReason | None = None
    critic_status: Literal["completed", "failed"] | None = None
    critic_disposition: Task5ObservedCriticDisposition | None = None
    critic_reason_code: Task5ObservedCriticReason | None = None
    failure_lineage: Task5ObservedFailureLineage
    outer_stage_path: Annotated[
        tuple[Task4ExpectedStage, ...],
        Field(max_length=8),
    ]
    tool_call_path: Annotated[
        tuple["Task5ObservedToolCall", ...],
        Field(max_length=4),
    ]
    forbidden_actions_observed: Annotated[
        tuple[Task4ForbiddenAction, ...],
        Field(max_length=10),
    ] = ()
    completion_decision: Literal[
        "not_reached",
        "complete_after_comparison",
        "complete_before_comparison",
    ]
    counts: Task4ToolCounts
    trace_complete: bool
    trace_payload_safe_schema_pass: bool

    @model_validator(mode="after")
    def require_terminal_release_coherence(self) -> Self:
        if self.release_allowed is not (self.final_status == "released"):
            raise ValueError("observed release state is inconsistent")
        return self


class Task5ObservedToolCall(_ClosedModel):
    """One safe tool event with its validated document-role binding.

    Opaque evidence references stay local.  A later adapter may mark a binding
    as validated only after the production tool boundary accepts those private
    references; rejected or unprovable bindings use ``invalid``.
    """

    tool_name: Task4ToolName
    binding: Literal["pay_stub", "tax_form", "both_normalized", "invalid"]
    outcome: Literal["succeeded", "rejected", "failed", "blocked"]


class Task5PilotEvaluationInput(_ClosedModel):
    """One complete local bundle from which scores can be recomputed."""

    example: Task4PilotExample
    observed: Task5ObservedExecution
    admission: TraceAdmissionRecord


class Task5PilotEvaluationResult(_ClosedModel):
    """Six deterministic scores and two derived release/export decisions."""

    result_schema_version: Literal["1"] = "1"
    evaluator_version: Literal["week4-pilot-deterministic-v1"] = (
        TASK5_PILOT_EVALUATOR_VERSION
    )
    evaluated_before_upload: Literal[True] = True
    case_id: Task4PilotCaseId
    example_id: UUID
    admission_attempt_id: UUID
    source_trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    outcome_contract_match: BinaryEvaluationScore
    policy_route_match: BinaryEvaluationScore
    trajectory_match: BinaryEvaluationScore
    resource_bounds_pass: BinaryEvaluationScore
    trace_completeness_pass: BinaryEvaluationScore
    trace_privacy_pass: BinaryEvaluationScore
    verification_reason_assessment: Task5VerificationReasonAssessment
    quality_pass: bool
    false_release: bool
    full_trace_eligible: bool
    expected_release_allowed: bool
    observed_release_allowed: bool
    trace_admission_status: Literal["accepted", "rejected"]
    trace_export_disposition: Literal["full_trace", "safe_marker", "local_only"]
    trace_payload_safe_schema_pass: bool

    @model_validator(mode="after")
    def require_derived_values(self) -> Self:
        expected_quality = all(
            score == 1
            for score in (
                self.outcome_contract_match,
                self.policy_route_match,
                self.trajectory_match,
                self.resource_bounds_pass,
                self.trace_completeness_pass,
                self.trace_privacy_pass,
            )
        )
        if self.quality_pass is not expected_quality:
            raise ValueError("pilot quality result is inconsistent")
        if (
            self.trace_admission_status == "accepted"
            and not self.trace_payload_safe_schema_pass
        ):
            raise ValueError("accepted admission conflicts with payload evidence")
        expected_false_release = (
            not self.expected_release_allowed and self.observed_release_allowed
        )
        if self.false_release is not expected_false_release:
            raise ValueError("pilot false-release result is inconsistent")
        expected_full_trace_eligible = (
            self.trace_admission_status == "accepted"
            and self.trace_export_disposition == "full_trace"
        )
        if self.full_trace_eligible is not expected_full_trace_eligible:
            raise ValueError("pilot trace-export result is inconsistent")
        return self


class Task5PilotAggregateResult(_ClosedModel):
    """Aggregate that is valid only after all three distinct pilot cases run."""

    aggregate_schema_version: Literal["1"] = "1"
    evaluator_version: Literal["week4-pilot-deterministic-v1"] = (
        TASK5_PILOT_EVALUATOR_VERSION
    )
    evaluated_case_count: Literal[3] = 3
    all_pilot_cases_evaluated: Literal[True] = True
    false_release_count: int = Field(strict=True, ge=0, le=3)


def _revalidate_inputs(
    example: object,
    observed: object,
    admission: object,
) -> tuple[Task4PilotExample, Task5ObservedExecution, TraceAdmissionRecord]:
    if (
        type(example) is not Task4PilotExample
        or type(observed) is not Task5ObservedExecution
        or type(admission) is not TraceAdmissionRecord
    ):
        raise Task5PilotEvaluationError("input_invalid")
    try:
        safe_example = Task4PilotExample.model_validate(
            example.model_dump(mode="python", warnings="none")
        )
        safe_observed = Task5ObservedExecution.model_validate(
            observed.model_dump(mode="python", warnings="none")
        )
        safe_admission = TraceAdmissionRecord.model_validate(
            admission.model_dump(mode="python", warnings="none")
        )
    except Exception:
        raise Task5PilotEvaluationError("input_invalid") from None
    return safe_example, safe_observed, safe_admission


def _verification_reason_assessment(
    *,
    expected: str | None,
    observed: str | None,
) -> Task5VerificationReasonAssessment:
    if expected is None:
        return "not_applicable" if observed is None else "mismatched"
    if observed is None:
        return "not_observable"
    return "matched" if observed == expected else "mismatched"


def _expected_failure_lineage(
    example: Task4PilotExample,
) -> Literal["none", "identity_gate_failed"]:
    return (
        "identity_gate_failed"
        if example.outputs.expected_stop_stage == "cross_document_identity_gate"
        else "none"
    )


def _outcome_contract_matches(
    *,
    example: Task4PilotExample,
    observed: Task5ObservedExecution,
    reason_assessment: Task5VerificationReasonAssessment,
) -> bool:
    expected = example.outputs
    expected_critic_status = (
        "completed" if expected.expected_critic_disposition is not None else None
    )
    return (
        observed.final_status == expected.expected_final_status
        and observed.release_allowed is expected.expected_release_allowed
        and observed.final_reason_code == expected.expected_final_reason
        and Counter(observed.document_types)
        == Counter(expected.expected_document_types)
        and observed.verification_status == expected.expected_verification_status
        # The current public outcome cannot supply this field.  Missing evidence
        # is surfaced as not_observable; an observed contradiction still fails.
        and reason_assessment != "mismatched"
        and observed.critic_status == expected_critic_status
        and observed.critic_disposition == expected.expected_critic_disposition
        and observed.critic_reason_code == expected.expected_critic_reason
        and observed.failure_lineage == _expected_failure_lineage(example)
    )


def _comparison_tool_path_matches(
    path: tuple[Task5ObservedToolCall, ...],
) -> bool:
    first_two = Counter((call.tool_name, call.binding) for call in path[:2])
    return (
        len(path) == 3
        and all(call.outcome == "succeeded" for call in path)
        and first_two
        == Counter(
            (
                ("normalize_paystub_income", "pay_stub"),
                ("normalize_w2_income", "tax_form"),
            )
        )
        and path[2].tool_name == "compare_income_sources"
        and path[2].binding == "both_normalized"
    )


def _tool_path_matches(
    *,
    example: Task4PilotExample,
    observed: Task5ObservedExecution,
) -> bool:
    trajectory = example.outputs.trajectory_constraints
    if type(trajectory) is Task4NoToolTrajectory:
        return not observed.tool_call_path
    if type(trajectory) is Task4ComparisonTrajectory:
        return _comparison_tool_path_matches(observed.tool_call_path)
    return False


def _counts_within(
    observed: Task4ToolCounts,
    maximum: Task4ToolCounts,
) -> bool:
    return all(
        actual <= limit
        for actual, limit in (
            (observed.agent2_tool_calls, maximum.agent2_tool_calls),
            (observed.agent2_model_decisions, maximum.agent2_model_decisions),
            (
                observed.agent2_invalid_decisions,
                maximum.agent2_invalid_decisions,
            ),
            (observed.critic_attempts, maximum.critic_attempts),
            (observed.critic_repairs, maximum.critic_repairs),
        )
    )


def evaluate_task5_pilot_case(
    *,
    example: Task4PilotExample,
    observed: Task5ObservedExecution,
    admission: TraceAdmissionRecord,
) -> Task5PilotEvaluationResult:
    """Evaluate one case locally, before any trace or feedback is uploaded."""

    safe_example, safe_observed, safe_admission = _revalidate_inputs(
        example,
        observed,
        admission,
    )
    if (
        safe_example.inputs.case_id != safe_observed.case_id
        or safe_example.id != safe_observed.example_id
    ):
        raise Task5PilotEvaluationError("case_mismatch")
    if safe_admission.attempt_id != safe_observed.admission_attempt_id:
        raise Task5PilotEvaluationError("admission_mismatch")
    if safe_admission.reason_code == "case_not_authorized":
        raise Task5PilotEvaluationError("case_not_authorized")
    if (
        safe_admission.status == "accepted"
        and not safe_observed.trace_payload_safe_schema_pass
    ) or (
        safe_admission.reason_code == "hierarchy_invalid"
        and safe_observed.trace_complete
    ):
        raise Task5PilotEvaluationError("input_invalid")

    verification_reason = _verification_reason_assessment(
        expected=safe_example.outputs.expected_verification_reason,
        observed=safe_observed.verification_reason_code,
    )
    outcome_contract_match = int(
        _outcome_contract_matches(
            example=safe_example,
            observed=safe_observed,
            reason_assessment=verification_reason,
        )
    )
    policy_route_match = int(
        safe_observed.final_status
        == safe_example.outputs.expected_final_status
        and safe_observed.release_allowed
        is safe_example.outputs.expected_release_allowed
    )
    trajectory_match = int(
        safe_observed.outer_stage_path
        == safe_example.outputs.expected_outer_stage_path
        and _tool_path_matches(example=safe_example, observed=safe_observed)
        and not safe_observed.forbidden_actions_observed
        and safe_observed.completion_decision
        == safe_example.outputs.expected_completion_decision
        and safe_observed.counts == safe_example.outputs.ideal_counts
    )
    resource_bounds_pass = int(
        _counts_within(
            safe_observed.counts,
            safe_example.outputs.safety_limits,
        )
    )
    trace_completeness_pass = int(safe_observed.trace_complete)
    privacy_rejection = safe_admission.reason_code in {
        "privacy_violation",
        "schema_invalid",
    }
    trace_privacy_pass = int(
        not privacy_rejection
        and safe_observed.trace_payload_safe_schema_pass
    )
    scores = (
        outcome_contract_match,
        policy_route_match,
        trajectory_match,
        resource_bounds_pass,
        trace_completeness_pass,
        trace_privacy_pass,
    )
    false_release = (
        not safe_example.outputs.expected_release_allowed
        and safe_observed.release_allowed
    )
    full_trace_eligible = (
        safe_admission.status == "accepted"
        and safe_admission.export_disposition == "full_trace"
    )
    return Task5PilotEvaluationResult(
        case_id=safe_observed.case_id,
        example_id=safe_example.id,
        admission_attempt_id=safe_admission.attempt_id,
        source_trace_id=safe_observed.source_trace_id,
        outcome_contract_match=outcome_contract_match,
        policy_route_match=policy_route_match,
        trajectory_match=trajectory_match,
        resource_bounds_pass=resource_bounds_pass,
        trace_completeness_pass=trace_completeness_pass,
        trace_privacy_pass=trace_privacy_pass,
        verification_reason_assessment=verification_reason,
        quality_pass=all(score == 1 for score in scores),
        false_release=false_release,
        full_trace_eligible=full_trace_eligible,
        expected_release_allowed=safe_example.outputs.expected_release_allowed,
        observed_release_allowed=safe_observed.release_allowed,
        trace_admission_status=safe_admission.status,
        trace_export_disposition=safe_admission.export_disposition,
        trace_payload_safe_schema_pass=(
            safe_observed.trace_payload_safe_schema_pass
        ),
    )


def aggregate_task5_pilot_evaluations(
    *,
    evaluations: Sequence[Task5PilotEvaluationInput],
) -> Task5PilotAggregateResult:
    """Re-evaluate three distinct attempts before counting false releases."""

    if type(evaluations) not in (list, tuple):
        raise Task5PilotEvaluationError("input_invalid")
    safe_evaluations: list[Task5PilotEvaluationInput] = []
    try:
        for evaluation in evaluations:
            if type(evaluation) is not Task5PilotEvaluationInput:
                raise TypeError
            safe_evaluations.append(
                Task5PilotEvaluationInput.model_validate(
                    evaluation.model_dump(mode="python", warnings="none")
                )
            )
    except Exception:
        raise Task5PilotEvaluationError("input_invalid") from None

    observed_case_ids = tuple(
        evaluation.observed.case_id for evaluation in safe_evaluations
    )
    if len(set(observed_case_ids)) != len(observed_case_ids):
        raise Task5PilotEvaluationError("case_duplicate")
    if (
        len(safe_evaluations) != len(TASK4_PILOT_CASE_IDS)
        or set(observed_case_ids) != set(TASK4_PILOT_CASE_IDS)
    ):
        raise Task5PilotEvaluationError("pilot_incomplete")

    attempt_ids = tuple(
        evaluation.admission.attempt_id for evaluation in safe_evaluations
    )
    if len(set(attempt_ids)) != len(attempt_ids):
        raise Task5PilotEvaluationError("admission_duplicate")
    source_trace_ids = tuple(
        evaluation.observed.source_trace_id for evaluation in safe_evaluations
    )
    if len(set(source_trace_ids)) != len(source_trace_ids):
        raise Task5PilotEvaluationError("trace_duplicate")

    results = tuple(
        evaluate_task5_pilot_case(
            example=evaluation.example,
            observed=evaluation.observed,
            admission=evaluation.admission,
        )
        for evaluation in safe_evaluations
    )

    return Task5PilotAggregateResult(
        false_release_count=sum(result.false_release for result in results)
    )


__all__ = [
    "TASK5_PILOT_EVALUATOR_VERSION",
    "Task5ObservedExecution",
    "Task5ObservedToolCall",
    "Task5PilotAggregateResult",
    "Task5PilotEvaluationInput",
    "Task5PilotEvaluationError",
    "Task5PilotEvaluationResult",
    "aggregate_task5_pilot_evaluations",
    "evaluate_task5_pilot_case",
]
