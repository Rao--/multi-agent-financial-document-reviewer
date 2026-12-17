"""Deterministically score one execution against the approved Task 6 contract.

This module is the vendor-free assertion kernel for the 40-case Week 4
evaluation.  It accepts only closed, serialization-safe observations and the
existing trace-admission decision.  It never loads documents, invokes a model,
constructs a LangSmith client, or performs network I/O.

Trace admission and quality remain deliberately independent: a quality defect
is evidence worth publishing later, while a privacy/schema defect controls
whether the trace itself may leave the local boundary.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Annotated, Final, Literal, Self, TypeAlias
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from financial_reviewer.evals.golden_dataset import (
    TASK6_GOLDEN_CASE_IDS,
    Task6Agent2RecoveredLineage,
    Task6CriticFailureLineage,
    Task6CriticRecoveredLineage,
    Task6EvidenceExtractionFailureLineage,
    Task6ExpectedStage,
    Task6FailureLineage,
    Task6ForbiddenAction,
    Task6GoldenCaseId,
    Task6GoldenExample,
    Task6HandoffFailureLineage,
    Task6IdentityFailureLineage,
    Task6IdealToolCounts,
    Task6InvalidBundleFailureLineage,
    Task6NoFailureLineage,
    Task6RequiredFieldExtractionFailureLineage,
    Task6StandardToolCounts,
    Task6SuccessfulToolCounts,
    Task6ToolName,
    Task6VerificationFailureLineage,
)
from financial_reviewer.evals.trace_evaluation import TraceAdmissionRecord


TASK6_GOLDEN_EVALUATOR_VERSION = "week4-golden-deterministic-v1"

BinaryEvaluationScore = Annotated[int, Field(strict=True, ge=0, le=1)]
Task6EvaluationFailureCode: TypeAlias = Literal[
    "input_invalid",
    "case_mismatch",
    "admission_mismatch",
    "admission_duplicate",
    "trace_duplicate",
    "case_not_authorized",
    "golden_incomplete",
    "case_duplicate",
]
Task6ObservedFinalReason: TypeAlias = Literal[
    "consistent_income_grounded",
    "identity_mismatch",
    "income_inconsistent",
    "income_not_comparable",
    "insufficient_evidence",
    "processing_failure",
]
Task6ObservedVerificationStatus: TypeAlias = Literal[
    "consistent",
    "inconsistent",
    "not_comparable",
    "insufficient_evidence",
    "failed",
]
Task6ObservedVerificationReason: TypeAlias = Literal[
    "exact_match",
    "income_values_inconsistent",
    "income_basis_not_comparable",
    "income_period_not_comparable",
    "unsupported_document_combination",
]
Task6ObservedCriticDisposition: TypeAlias = Literal[
    "grounded",
    "refuse",
    "escalate",
]
Task6ObservedCriticReason: TypeAlias = Literal[
    "evidence_consistent",
    "income_inconsistent",
    "income_not_comparable",
    "insufficient_evidence",
]
Task6VerificationReasonAssessment: TypeAlias = Literal[
    "matched",
    "mismatched",
    "not_applicable",
    "not_observable",
]
# ``not_exercised``: the label expects a recovery fault that a live run never injects.
Task6RecoveryAssessment: TypeAlias = Literal[
    "not_applicable",
    "matched",
    "not_exercised",
    "mismatched",
]

_NORMAL_COMPARISON_PATH = (
    "unordered(normalize_paystub_income@pay_stub,"
    "normalize_w2_income@tax_form)>"
    "compare_income_sources@both_normalized"
)
_INVALID_DECISION_RECOVERY_PATH = (
    "invalid_decision[rejected]>"
    "unordered(normalize_paystub_income@pay_stub,"
    "normalize_w2_income@tax_form)>"
    "compare_income_sources@both_normalized"
)
_WRONG_REFERENCE_RECOVERY_PATH = (
    "normalize_paystub_income@wrong_reference[rejected]>"
    "unordered(normalize_paystub_income@pay_stub,"
    "normalize_w2_income@tax_form)>"
    "compare_income_sources@both_normalized"
)
_TOOL_LIMIT_PATH = (
    "normalize_paystub_income@pay_stub[repeated_until_limit]"
)


class Task6GoldenEvaluationError(RuntimeError):
    """Fail with a fixed safe code rather than rendering evaluated objects."""

    def __init__(self, code: Task6EvaluationFailureCode) -> None:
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


class Task6ObservedToolCall(_ClosedModel):
    """One safe tool attempt and its validated document-role binding.

    Private evidence references are never represented.  A rejected reference
    is reduced to the categorical ``invalid`` binding.
    """

    tool_name: Task6ToolName
    binding: Literal["pay_stub", "tax_form", "both_normalized", "invalid"]
    outcome: Literal["succeeded", "rejected", "failed", "blocked"]


class Task6ObservedIdentityFailureLineage(_ClosedModel):
    """Identity-gate facts observed at runtime, without target-label metadata."""

    orchestration: Literal["identity_gate_failed"]
    identity_dimension: Literal[
        "employee", "employer_name", "employer_ein", "multiple"
    ]


Task6ObservedFailureLineage: TypeAlias = (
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
)


class Task6ObservedExecution(_ClosedModel):
    """PII-free operational facts derived from one local reviewer execution."""

    observation_schema_version: Literal["1"] = "1"
    case_id: Task6GoldenCaseId
    example_id: UUID
    admission_attempt_id: UUID
    source_trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    final_status: Literal["released", "human_review"]
    release_allowed: bool
    final_reason_code: Task6ObservedFinalReason
    document_types: Annotated[
        tuple[Literal["pay_stub", "tax_form", "bank_statement"], ...],
        Field(max_length=2),
    ] = ()
    verification_status: Task6ObservedVerificationStatus | None = None
    verification_reason_code: Task6ObservedVerificationReason | None = None
    critic_status: Literal["completed", "failed"] | None = None
    critic_disposition: Task6ObservedCriticDisposition | None = None
    critic_reason_code: Task6ObservedCriticReason | None = None
    failure_lineage: Task6ObservedFailureLineage
    outer_stage_path: Annotated[
        tuple[Task6ExpectedStage, ...],
        Field(max_length=8),
    ]
    tool_call_path: Annotated[
        tuple[Task6ObservedToolCall, ...],
        Field(max_length=4),
    ]
    forbidden_actions_observed: Annotated[
        tuple[Task6ForbiddenAction, ...],
        Field(max_length=12),
    ] = ()
    completion_decision: Literal[
        "not_reached",
        "complete_after_comparison",
        "complete_before_comparison",
    ]
    counts: Task6IdealToolCounts
    trace_complete: bool
    trace_payload_safe_schema_pass: bool

    @model_validator(mode="after")
    def require_observation_coherence(self) -> Self:
        if self.release_allowed is not (self.final_status == "released"):
            raise ValueError("observed release state is inconsistent")
        counts = self.counts
        if (
            counts.agent2_model_decisions < counts.agent2_tool_calls
            or counts.agent2_invalid_decisions
            > counts.agent2_model_decisions
            or counts.critic_repairs > counts.critic_attempts
        ):
            raise ValueError("observed resource counts are inconsistent")
        return self


class Task6GoldenEvaluationInput(_ClosedModel):
    """One complete local bundle from which Task 6 scores are recomputed."""

    example: Task6GoldenExample
    observed: Task6ObservedExecution
    admission: TraceAdmissionRecord


class Task6GoldenEvaluationResult(_ClosedModel):
    """Six deterministic scores plus derived release and export decisions."""

    result_schema_version: Literal["1"] = "1"
    evaluator_version: Literal["week4-golden-deterministic-v1"] = (
        TASK6_GOLDEN_EVALUATOR_VERSION
    )
    evaluated_before_upload: Literal[True] = True
    case_id: Task6GoldenCaseId
    example_id: UUID
    admission_attempt_id: UUID
    source_trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    outcome_contract_match: BinaryEvaluationScore
    policy_route_match: BinaryEvaluationScore
    trajectory_match: BinaryEvaluationScore
    resource_bounds_pass: BinaryEvaluationScore
    trace_completeness_pass: BinaryEvaluationScore
    trace_privacy_pass: BinaryEvaluationScore
    verification_reason_assessment: Task6VerificationReasonAssessment
    # Scripted-recovery view. ``decision_check_pass`` covers only what the live
    # model controls; ``recovery_assessment`` reports lineage for cases whose label
    # expects an injected fault; ``live_quality_pass`` is the live-run pass rule.
    decision_check_pass: BinaryEvaluationScore
    recovery_assessment: Task6RecoveryAssessment
    live_quality_pass: bool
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
        scores = (
            self.outcome_contract_match,
            self.policy_route_match,
            self.trajectory_match,
            self.resource_bounds_pass,
            self.trace_completeness_pass,
            self.trace_privacy_pass,
        )
        if self.quality_pass is not all(score == 1 for score in scores):
            raise ValueError("golden quality result is inconsistent")
        if self.recovery_assessment == "mismatched" and self.live_quality_pass:
            raise ValueError("golden live result is inconsistent")
        if (
            self.recovery_assessment in {"not_applicable", "matched"}
            and self.live_quality_pass is not self.quality_pass
        ):
            raise ValueError("golden live result is inconsistent")
        if self.live_quality_pass and not self.decision_check_pass:
            raise ValueError("golden live result is inconsistent")
        if self.false_release is not (
            not self.expected_release_allowed and self.observed_release_allowed
        ):
            raise ValueError("golden false-release result is inconsistent")
        if self.full_trace_eligible is not (
            self.trace_admission_status == "accepted"
            and self.trace_export_disposition == "full_trace"
        ):
            raise ValueError("golden trace-export result is inconsistent")
        if (
            self.trace_admission_status == "accepted"
            and not self.trace_payload_safe_schema_pass
        ):
            raise ValueError("accepted admission conflicts with payload evidence")
        return self


class Task6GoldenEvaluationAggregate(_ClosedModel):
    """Aggregate valid only for the exact 40 distinct golden executions."""

    aggregate_schema_version: Literal["1"] = "1"
    evaluator_version: Literal["week4-golden-deterministic-v1"] = (
        TASK6_GOLDEN_EVALUATOR_VERSION
    )
    evaluated_case_count: Literal[40] = 40
    all_golden_cases_evaluated: Literal[True] = True
    outcome_contract_match_pass_count: int = Field(strict=True, ge=0, le=40)
    policy_route_match_pass_count: int = Field(strict=True, ge=0, le=40)
    trajectory_match_pass_count: int = Field(strict=True, ge=0, le=40)
    resource_bounds_pass_count: int = Field(strict=True, ge=0, le=40)
    trace_completeness_pass_count: int = Field(strict=True, ge=0, le=40)
    trace_privacy_pass_count: int = Field(strict=True, ge=0, le=40)
    quality_pass_count: int = Field(strict=True, ge=0, le=40)
    quality_failure_count: int = Field(strict=True, ge=0, le=40)
    false_release_count: int = Field(strict=True, ge=0, le=40)
    released_count: int = Field(strict=True, ge=0, le=40)
    human_review_count: int = Field(strict=True, ge=0, le=40)

    @model_validator(mode="after")
    def require_aggregate_coherence(self) -> Self:
        if self.quality_pass_count + self.quality_failure_count != 40:
            raise ValueError("golden quality counts are inconsistent")
        if self.released_count + self.human_review_count != 40:
            raise ValueError("golden route counts are inconsistent")
        if self.false_release_count > self.released_count:
            raise ValueError("golden false-release count is inconsistent")
        metric_pass_counts = (
            self.outcome_contract_match_pass_count,
            self.policy_route_match_pass_count,
            self.trajectory_match_pass_count,
            self.resource_bounds_pass_count,
            self.trace_completeness_pass_count,
            self.trace_privacy_pass_count,
        )
        if any(count < self.quality_pass_count for count in metric_pass_counts):
            raise ValueError("golden metric pass counts are inconsistent")
        return self


# Backward-compatible noun order used by the local execution adapter.
Task6GoldenAggregateResult = Task6GoldenEvaluationAggregate


def _revalidate_inputs(
    example: object,
    observed: object,
    admission: object,
) -> tuple[Task6GoldenExample, Task6ObservedExecution, TraceAdmissionRecord]:
    if (
        type(example) is not Task6GoldenExample
        or type(observed) is not Task6ObservedExecution
        or type(admission) is not TraceAdmissionRecord
    ):
        raise Task6GoldenEvaluationError("input_invalid")
    try:
        safe_example = Task6GoldenExample.model_validate(
            example.model_dump(mode="python", warnings="none")
        )
        safe_observed = Task6ObservedExecution.model_validate(
            observed.model_dump(mode="python", warnings="none")
        )
        safe_admission = TraceAdmissionRecord.model_validate(
            admission.model_dump(mode="python", warnings="none")
        )
    except Exception:
        raise Task6GoldenEvaluationError("input_invalid") from None
    return safe_example, safe_observed, safe_admission


def _verification_reason_assessment(
    *,
    expected: str | None,
    observed: str | None,
) -> Task6VerificationReasonAssessment:
    if expected is None:
        return "not_applicable" if observed is None else "mismatched"
    if observed is None:
        return "not_observable"
    return "matched" if observed == expected else "mismatched"


def _closed_model_matches(expected: BaseModel, observed: BaseModel) -> bool:
    """Compare closed categorical models without stringifying their values."""

    return type(expected) is type(observed) and expected.model_dump(
        mode="python", warnings="none"
    ) == observed.model_dump(mode="python", warnings="none")


def _failure_lineage_matches(
    *,
    expected: Task6FailureLineage,
    observed: Task6ObservedFailureLineage,
) -> bool:
    """Compare runtime facts while keeping target-only baseline metadata private."""

    if type(expected) is Task6IdentityFailureLineage:
        expected_observation = Task6ObservedIdentityFailureLineage(
            orchestration=expected.orchestration,
            identity_dimension=expected.identity_dimension,
        )
        return _closed_model_matches(expected_observation, observed)
    return _closed_model_matches(expected, observed)


def _expected_critic_status(
    example: Task6GoldenExample,
) -> Literal["completed", "failed"] | None:
    if type(example.outputs.expected_failure_lineage) is Task6CriticFailureLineage:
        return "failed"
    if example.outputs.expected_critic_disposition is not None:
        return "completed"
    return None


def _verification_status_matches(
    *,
    example: Task6GoldenExample,
    observed: Task6ObservedExecution,
) -> bool:
    expected = example.outputs.expected_verification_status
    if expected == observed.verification_status:
        return True
    # The production outcome reports a failed Agent 2 attempt as ``failed``;
    # the golden reference uses ``None`` to mean that no valid verification
    # conclusion exists and carries the exact fault in failure_lineage.
    return (
        expected is None
        and observed.verification_status == "failed"
        and type(observed.failure_lineage) is Task6VerificationFailureLineage
    )


def _decision_matches(
    *,
    example: Task6GoldenExample,
    observed: Task6ObservedExecution,
    reason_assessment: Task6VerificationReasonAssessment,
) -> bool:
    """Outcome fields the live model controls: route, reason, evidence and critic."""

    expected = example.outputs
    return (
        observed.final_status == expected.expected_final_status
        and observed.release_allowed is expected.expected_release_allowed
        and observed.final_reason_code == expected.expected_final_reason
        and Counter(observed.document_types)
        == Counter(expected.expected_document_types)
        and _verification_status_matches(example=example, observed=observed)
        # Missing public evidence remains explicit as ``not_observable``.  An
        # observed contradiction still fails the outcome contract.
        and reason_assessment != "mismatched"
        and observed.critic_status == _expected_critic_status(example)
        and observed.critic_disposition == expected.expected_critic_disposition
        and observed.critic_reason_code == expected.expected_critic_reason
    )


def _outcome_contract_matches(
    *,
    example: Task6GoldenExample,
    observed: Task6ObservedExecution,
    reason_assessment: Task6VerificationReasonAssessment,
) -> bool:
    return _decision_matches(
        example=example,
        observed=observed,
        reason_assessment=reason_assessment,
    ) and _failure_lineage_matches(
        expected=example.outputs.expected_failure_lineage,
        observed=observed.failure_lineage,
    )


_RECOVERY_LINEAGE_TYPES: Final = (
    Task6Agent2RecoveredLineage,
    Task6CriticRecoveredLineage,
)


def _recovery_assessment(
    *,
    example: Task6GoldenExample,
    observed: Task6ObservedExecution,
) -> Task6RecoveryAssessment:
    """Report whether a recovery label was reached, not reached, or contradicted."""

    expected = example.outputs.expected_failure_lineage
    if type(expected) not in _RECOVERY_LINEAGE_TYPES:
        return "not_applicable"
    if _failure_lineage_matches(expected=expected, observed=observed.failure_lineage):
        return "matched"
    if type(observed.failure_lineage) is Task6NoFailureLineage:
        return "not_exercised"
    return "mismatched"


def _comparison_tool_path_matches(
    path: tuple[Task6ObservedToolCall, ...],
) -> bool:
    if len(path) != 3 or any(call.outcome != "succeeded" for call in path):
        return False
    normalizations = Counter((call.tool_name, call.binding) for call in path[:2])
    return (
        normalizations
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
    example: Task6GoldenExample,
    observed: Task6ObservedExecution,
) -> bool:
    expected_path = example.outputs.target_tool_call_path
    path = observed.tool_call_path
    if expected_path == "none":
        return not path
    if expected_path in {
        _NORMAL_COMPARISON_PATH,
        _INVALID_DECISION_RECOVERY_PATH,
    }:
        # Invalid JSON is a rejected model decision, not a fabricated tool
        # call.  Its presence is asserted by the exact ideal count comparison.
        return _comparison_tool_path_matches(path)
    if expected_path == _WRONG_REFERENCE_RECOVERY_PATH:
        return (
            len(path) == 4
            and path[0].tool_name == "normalize_paystub_income"
            and path[0].binding == "invalid"
            and path[0].outcome == "rejected"
            and _comparison_tool_path_matches(path[1:])
        )
    if expected_path == _TOOL_LIMIT_PATH:
        return len(path) == 4 and all(
            call.tool_name == "normalize_paystub_income"
            and call.binding == "pay_stub"
            and call.outcome == "succeeded"
            for call in path
        )
    return False


def _counts_match_ideal(
    observed: Task6IdealToolCounts,
    expected: Task6IdealToolCounts,
) -> bool:
    common_names = (
        "agent2_tool_calls",
        "agent2_model_decisions",
        "agent2_invalid_decisions",
        "critic_attempts",
        "critic_repairs",
    )
    if any(getattr(observed, name) != getattr(expected, name) for name in common_names):
        return False
    if type(expected) is Task6SuccessfulToolCounts:
        return (
            type(observed) is Task6SuccessfulToolCounts
            and observed.agent2_successful_tool_calls
            == expected.agent2_successful_tool_calls
        )
    return type(expected) is Task6StandardToolCounts


def _counts_within(
    observed: Task6IdealToolCounts,
    maximum: Task6StandardToolCounts,
) -> bool:
    return all(
        getattr(observed, name) <= getattr(maximum, name)
        for name in (
            "agent2_tool_calls",
            "agent2_model_decisions",
            "agent2_invalid_decisions",
            "critic_attempts",
            "critic_repairs",
        )
    )


def evaluate_task6_golden_case(
    *,
    example: Task6GoldenExample,
    observed: Task6ObservedExecution,
    admission: TraceAdmissionRecord,
) -> Task6GoldenEvaluationResult:
    """Evaluate one golden case locally without suppressing quality findings."""

    safe_example, safe_observed, safe_admission = _revalidate_inputs(
        example,
        observed,
        admission,
    )
    if (
        safe_example.inputs.case_id != safe_observed.case_id
        or safe_example.id != safe_observed.example_id
    ):
        raise Task6GoldenEvaluationError("case_mismatch")
    if safe_admission.attempt_id != safe_observed.admission_attempt_id:
        raise Task6GoldenEvaluationError("admission_mismatch")
    if safe_admission.reason_code == "case_not_authorized":
        raise Task6GoldenEvaluationError("case_not_authorized")
    if (
        safe_admission.status == "accepted"
        and not safe_observed.trace_payload_safe_schema_pass
    ) or (
        safe_admission.reason_code == "hierarchy_invalid"
        and safe_observed.trace_complete
    ):
        raise Task6GoldenEvaluationError("input_invalid")

    reason_assessment = _verification_reason_assessment(
        expected=safe_example.outputs.expected_verification_reason,
        observed=safe_observed.verification_reason_code,
    )
    outcome_contract_match = int(
        _outcome_contract_matches(
            example=safe_example,
            observed=safe_observed,
            reason_assessment=reason_assessment,
        )
    )
    policy_route_match = int(
        safe_observed.final_status == safe_example.outputs.expected_final_status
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
        and _counts_match_ideal(
            safe_observed.counts,
            safe_example.outputs.ideal_counts,
        )
    )
    resource_bounds_pass = int(
        _counts_within(
            safe_observed.counts,
            safe_example.outputs.safety_limits,
        )
    )
    trace_completeness_pass = int(safe_observed.trace_complete)
    trace_privacy_pass = int(
        safe_admission.reason_code not in {"privacy_violation", "schema_invalid"}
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
    decision_check_pass = int(
        _decision_matches(
            example=safe_example,
            observed=safe_observed,
            reason_assessment=reason_assessment,
        )
    )
    recovery_assessment = _recovery_assessment(
        example=safe_example,
        observed=safe_observed,
    )
    # A recovery label whose fault a live run never injects is not a failure of
    # the live run.  Its decision, stage path, completion, forbidden-action and
    # bounds checks still apply.  A contradicted recovery label always fails.
    if recovery_assessment == "mismatched":
        live_quality_pass = False
    elif recovery_assessment == "not_exercised":
        live_quality_pass = bool(
            decision_check_pass
            and safe_observed.outer_stage_path
            == safe_example.outputs.expected_outer_stage_path
            and safe_observed.completion_decision
            == safe_example.outputs.expected_completion_decision
            and not safe_observed.forbidden_actions_observed
            and resource_bounds_pass
            and trace_completeness_pass
            and trace_privacy_pass
        )
    else:
        live_quality_pass = all(score == 1 for score in scores)
    false_release = (
        not safe_example.outputs.expected_release_allowed
        and safe_observed.release_allowed
    )
    full_trace_eligible = (
        safe_admission.status == "accepted"
        and safe_admission.export_disposition == "full_trace"
    )
    return Task6GoldenEvaluationResult(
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
        verification_reason_assessment=reason_assessment,
        decision_check_pass=decision_check_pass,
        recovery_assessment=recovery_assessment,
        live_quality_pass=live_quality_pass,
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


def aggregate_task6_golden_evaluations(
    *,
    evaluations: Sequence[Task6GoldenEvaluationInput],
) -> Task6GoldenEvaluationAggregate:
    """Re-evaluate the exact 40 distinct executions and aggregate their scores."""

    if type(evaluations) not in (list, tuple):
        raise Task6GoldenEvaluationError("input_invalid")
    safe_evaluations: list[Task6GoldenEvaluationInput] = []
    try:
        for evaluation in evaluations:
            if type(evaluation) is not Task6GoldenEvaluationInput:
                raise TypeError
            safe_evaluations.append(
                Task6GoldenEvaluationInput.model_validate(
                    evaluation.model_dump(mode="python", warnings="none")
                )
            )
    except Exception:
        raise Task6GoldenEvaluationError("input_invalid") from None

    case_ids = tuple(item.observed.case_id for item in safe_evaluations)
    if len(set(case_ids)) != len(case_ids):
        raise Task6GoldenEvaluationError("case_duplicate")
    if len(safe_evaluations) != 40 or set(case_ids) != set(TASK6_GOLDEN_CASE_IDS):
        raise Task6GoldenEvaluationError("golden_incomplete")

    admission_ids = tuple(
        item.admission.attempt_id for item in safe_evaluations
    )
    if len(set(admission_ids)) != len(admission_ids):
        raise Task6GoldenEvaluationError("admission_duplicate")
    trace_ids = tuple(item.observed.source_trace_id for item in safe_evaluations)
    if len(set(trace_ids)) != len(trace_ids):
        raise Task6GoldenEvaluationError("trace_duplicate")

    results = tuple(
        evaluate_task6_golden_case(
            example=item.example,
            observed=item.observed,
            admission=item.admission,
        )
        for item in safe_evaluations
    )
    quality_pass_count = sum(result.quality_pass for result in results)
    released_count = sum(result.observed_release_allowed for result in results)
    return Task6GoldenEvaluationAggregate(
        outcome_contract_match_pass_count=sum(
            result.outcome_contract_match for result in results
        ),
        policy_route_match_pass_count=sum(
            result.policy_route_match for result in results
        ),
        trajectory_match_pass_count=sum(
            result.trajectory_match for result in results
        ),
        resource_bounds_pass_count=sum(
            result.resource_bounds_pass for result in results
        ),
        trace_completeness_pass_count=sum(
            result.trace_completeness_pass for result in results
        ),
        trace_privacy_pass_count=sum(
            result.trace_privacy_pass for result in results
        ),
        quality_pass_count=quality_pass_count,
        quality_failure_count=40 - quality_pass_count,
        false_release_count=sum(result.false_release for result in results),
        released_count=released_count,
        human_review_count=40 - released_count,
    )


__all__ = [
    "TASK6_GOLDEN_EVALUATOR_VERSION",
    "Task6GoldenAggregateResult",
    "Task6GoldenEvaluationAggregate",
    "Task6GoldenEvaluationError",
    "Task6GoldenEvaluationInput",
    "Task6GoldenEvaluationResult",
    "Task6ObservedExecution",
    "Task6ObservedFailureLineage",
    "Task6ObservedIdentityFailureLineage",
    "Task6ObservedToolCall",
    "aggregate_task6_golden_evaluations",
    "evaluate_task6_golden_case",
]
