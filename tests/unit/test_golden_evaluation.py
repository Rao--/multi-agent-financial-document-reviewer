"""Task 6C.1 golden evaluators remain deterministic and vendor-free."""

from __future__ import annotations

import socket
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from financial_reviewer.evals.golden_dataset import (
    TASK6_GOLDEN_CASE_IDS,
    Task6CriticFailureLineage,
    Task6GoldenExample,
    Task6IdentityFailureLineage,
    Task6NoFailureLineage,
    Task6VerificationFailureLineage,
    load_task6_golden_manifest,
)
from financial_reviewer.evals.golden_evaluation import (
    Task6GoldenEvaluationError,
    Task6GoldenEvaluationInput,
    Task6GoldenEvaluationResult,
    Task6ObservedExecution,
    Task6ObservedIdentityFailureLineage,
    Task6ObservedToolCall,
    aggregate_task6_golden_evaluations,
    evaluate_task6_golden_case,
)
from financial_reviewer.evals.trace_evaluation import TraceAdmissionRecord


_NORMAL_PATH = (
    "unordered(normalize_paystub_income@pay_stub,"
    "normalize_w2_income@tax_form)>"
    "compare_income_sources@both_normalized"
)
_INVALID_PATH = (
    "invalid_decision[rejected]>"
    "unordered(normalize_paystub_income@pay_stub,"
    "normalize_w2_income@tax_form)>"
    "compare_income_sources@both_normalized"
)
_WRONG_REFERENCE_PATH = (
    "normalize_paystub_income@wrong_reference[rejected]>"
    "unordered(normalize_paystub_income@pay_stub,"
    "normalize_w2_income@tax_form)>"
    "compare_income_sources@both_normalized"
)
_TOOL_LIMIT_PATH = (
    "normalize_paystub_income@pay_stub[repeated_until_limit]"
)


def _tool_call(
    tool_name: str,
    binding: str,
    outcome: str = "succeeded",
) -> Task6ObservedToolCall:
    return Task6ObservedToolCall(
        tool_name=tool_name,
        binding=binding,
        outcome=outcome,
    )


_COMPARISON_CALLS = (
    _tool_call("normalize_paystub_income", "pay_stub"),
    _tool_call("normalize_w2_income", "tax_form"),
    _tool_call("compare_income_sources", "both_normalized"),
)


def _observed_tool_path(example: Task6GoldenExample) -> tuple[Task6ObservedToolCall, ...]:
    expected = example.outputs.target_tool_call_path
    if expected == "none":
        return ()
    if expected in {_NORMAL_PATH, _INVALID_PATH}:
        return _COMPARISON_CALLS
    if expected == _WRONG_REFERENCE_PATH:
        return (
            _tool_call("normalize_paystub_income", "invalid", "rejected"),
            *_COMPARISON_CALLS,
        )
    if expected == _TOOL_LIMIT_PATH:
        return tuple(
            _tool_call("normalize_paystub_income", "pay_stub")
            for _ in range(4)
        )
    raise AssertionError("unrecognized closed test path")


def _critic_status(
    example: Task6GoldenExample,
) -> str | None:
    if type(example.outputs.expected_failure_lineage) is Task6CriticFailureLineage:
        return "failed"
    if example.outputs.expected_critic_disposition is not None:
        return "completed"
    return None


def _accepted_admission(attempt_id: UUID) -> TraceAdmissionRecord:
    return TraceAdmissionRecord(
        attempt_id=attempt_id,
        status="accepted",
        export_disposition="full_trace",
    )


def _evaluation_input(
    example: Task6GoldenExample,
    index: int,
    *,
    attempt_id: UUID | None = None,
    trace_id: str | None = None,
) -> Task6GoldenEvaluationInput:
    expected = example.outputs
    safe_attempt_id = attempt_id or uuid4()
    verification_status = expected.expected_verification_status
    if type(expected.expected_failure_lineage) is Task6VerificationFailureLineage:
        verification_status = "failed"
    failure_lineage = expected.expected_failure_lineage
    if type(failure_lineage) is Task6IdentityFailureLineage:
        failure_lineage = Task6ObservedIdentityFailureLineage(
            orchestration=failure_lineage.orchestration,
            identity_dimension=failure_lineage.identity_dimension,
        )
    observed = Task6ObservedExecution(
        case_id=example.inputs.case_id,
        example_id=example.id,
        admission_attempt_id=safe_attempt_id,
        source_trace_id=trace_id or f"{index + 1:032x}",
        final_status=expected.expected_final_status,
        release_allowed=expected.expected_release_allowed,
        final_reason_code=expected.expected_final_reason,
        document_types=expected.expected_document_types,
        verification_status=verification_status,
        verification_reason_code=expected.expected_verification_reason,
        critic_status=_critic_status(example),
        critic_disposition=expected.expected_critic_disposition,
        critic_reason_code=expected.expected_critic_reason,
        failure_lineage=failure_lineage,
        outer_stage_path=expected.expected_outer_stage_path,
        tool_call_path=_observed_tool_path(example),
        completion_decision=expected.expected_completion_decision,
        counts=expected.ideal_counts,
        trace_complete=True,
        trace_payload_safe_schema_pass=True,
    )
    return Task6GoldenEvaluationInput(
        example=example,
        observed=observed,
        admission=_accepted_admission(safe_attempt_id),
    )


def _replace_observed(
    evaluation: Task6GoldenEvaluationInput,
    **updates: object,
) -> Task6GoldenEvaluationInput:
    values = evaluation.observed.model_dump(mode="python", warnings="none")
    values.update(updates)
    return Task6GoldenEvaluationInput(
        example=evaluation.example,
        observed=Task6ObservedExecution.model_validate(values),
        admission=evaluation.admission,
    )


@pytest.fixture(scope="module")
def evaluation_inputs() -> tuple[Task6GoldenEvaluationInput, ...]:
    manifest = load_task6_golden_manifest()
    return tuple(
        _evaluation_input(example, index)
        for index, example in enumerate(manifest.examples)
    )


def test_all_40_contract_paths_score_without_langsmith(
    evaluation_inputs: tuple[Task6GoldenEvaluationInput, ...],
) -> None:
    results = tuple(
        evaluate_task6_golden_case(
            example=item.example,
            observed=item.observed,
            admission=item.admission,
        )
        for item in evaluation_inputs
    )

    assert tuple(result.case_id for result in results) == TASK6_GOLDEN_CASE_IDS
    assert all(result.quality_pass for result in results)
    assert all(not result.false_release for result in results)
    assert all(result.full_trace_eligible for result in results)
    assert {
        result.verification_reason_assessment for result in results
    } == {"matched", "not_applicable"}

    aggregate = aggregate_task6_golden_evaluations(
        evaluations=evaluation_inputs,
    )
    assert aggregate.outcome_contract_match_pass_count == 40
    assert aggregate.policy_route_match_pass_count == 40
    assert aggregate.trajectory_match_pass_count == 40
    assert aggregate.resource_bounds_pass_count == 40
    assert aggregate.trace_completeness_pass_count == 40
    assert aggregate.trace_privacy_pass_count == 40
    assert aggregate.quality_pass_count == 40
    assert aggregate.quality_failure_count == 0
    assert aggregate.false_release_count == 0
    assert aggregate.released_count == 23
    assert aggregate.human_review_count == 17


def test_normalization_order_is_commutative_but_comparison_stays_last(
    evaluation_inputs: tuple[Task6GoldenEvaluationInput, ...],
) -> None:
    happy = evaluation_inputs[0]
    reverse = (
        _tool_call("normalize_w2_income", "tax_form"),
        _tool_call("normalize_paystub_income", "pay_stub"),
        _tool_call("compare_income_sources", "both_normalized"),
    )
    result = evaluate_task6_golden_case(
        example=happy.example,
        observed=_replace_observed(happy, tool_call_path=reverse).observed,
        admission=happy.admission,
    )
    assert result.trajectory_match == 1

    invalid_order = (
        _tool_call("compare_income_sources", "both_normalized"),
        *_COMPARISON_CALLS[:2],
    )
    mismatched = evaluate_task6_golden_case(
        example=happy.example,
        observed=_replace_observed(
            happy,
            tool_call_path=invalid_order,
            forbidden_actions_observed=("compare_before_both_normalizations",),
        ).observed,
        admission=happy.admission,
    )
    assert mismatched.trajectory_match == 0


def test_rich_failure_lineage_is_compared_by_closed_type_and_values(
    evaluation_inputs: tuple[Task6GoldenEvaluationInput, ...],
) -> None:
    identity = next(
        item
        for item in evaluation_inputs
        if item.observed.case_id == "FDR-E2E-EDGE-001"
    )
    assert type(identity.example.outputs.expected_failure_lineage) is (
        Task6IdentityFailureLineage
    )
    assert (
        identity.example.outputs.expected_failure_lineage.current_baseline_gap_expected
    )
    assert type(identity.observed.failure_lineage) is (
        Task6ObservedIdentityFailureLineage
    )
    assert identity.observed.failure_lineage.model_dump() == {
        "orchestration": "identity_gate_failed",
        "identity_dimension": "employee",
    }
    assert (
        "current_baseline_gap_expected"
        not in identity.observed.failure_lineage.model_dump()
    )
    matching = evaluate_task6_golden_case(
        example=identity.example,
        observed=identity.observed,
        admission=identity.admission,
    )
    assert matching.outcome_contract_match == 1

    changed = _replace_observed(
        identity,
        failure_lineage=Task6NoFailureLineage(),
    )

    result = evaluate_task6_golden_case(
        example=changed.example,
        observed=changed.observed,
        admission=changed.admission,
    )

    assert result.outcome_contract_match == 0
    assert result.policy_route_match == 1
    assert result.trajectory_match == 1
    assert result.false_release is False

    wrong_dimension = _replace_observed(
        identity,
        failure_lineage=Task6ObservedIdentityFailureLineage(
            orchestration="identity_gate_failed",
            identity_dimension="employer_name",
        ),
    )
    mismatched = evaluate_task6_golden_case(
        example=wrong_dimension.example,
        observed=wrong_dimension.observed,
        admission=wrong_dimension.admission,
    )
    assert mismatched.outcome_contract_match == 0


def test_non_identity_failure_lineages_still_require_exact_type_and_values(
    evaluation_inputs: tuple[Task6GoldenEvaluationInput, ...],
) -> None:
    verification_failure = next(
        item
        for item in evaluation_inputs
        if type(item.example.outputs.expected_failure_lineage)
        is Task6VerificationFailureLineage
    )
    matching = evaluate_task6_golden_case(
        example=verification_failure.example,
        observed=verification_failure.observed,
        admission=verification_failure.admission,
    )
    changed = _replace_observed(
        verification_failure,
        failure_lineage=Task6NoFailureLineage(),
    )
    mismatched = evaluate_task6_golden_case(
        example=changed.example,
        observed=changed.observed,
        admission=changed.admission,
    )

    assert matching.outcome_contract_match == 1
    assert mismatched.outcome_contract_match == 0


def test_false_release_is_reported_and_does_not_suppress_trace(
    evaluation_inputs: tuple[Task6GoldenEvaluationInput, ...],
) -> None:
    identity = next(
        item
        for item in evaluation_inputs
        if item.observed.case_id == "FDR-E2E-EDGE-001"
    )
    released = _replace_observed(
        identity,
        final_status="released",
        release_allowed=True,
    )

    result = evaluate_task6_golden_case(
        example=released.example,
        observed=released.observed,
        admission=released.admission,
    )

    assert result.outcome_contract_match == 0
    assert result.policy_route_match == 0
    assert result.false_release is True
    assert result.quality_pass is False
    assert result.full_trace_eligible is True


def test_aggregate_rejects_missing_and_duplicate_cases(
    evaluation_inputs: tuple[Task6GoldenEvaluationInput, ...],
) -> None:
    with pytest.raises(Task6GoldenEvaluationError, match="golden_incomplete"):
        aggregate_task6_golden_evaluations(evaluations=evaluation_inputs[:-1])

    duplicate = (*evaluation_inputs[:-1], evaluation_inputs[0])
    with pytest.raises(Task6GoldenEvaluationError, match="case_duplicate"):
        aggregate_task6_golden_evaluations(evaluations=duplicate)


def test_aggregate_rejects_duplicate_admission_and_trace_ids(
    evaluation_inputs: tuple[Task6GoldenEvaluationInput, ...],
) -> None:
    first, second, *remaining = evaluation_inputs
    shared_attempt = first.admission.attempt_id
    duplicate_admission_second = _replace_observed(
        second,
        admission_attempt_id=shared_attempt,
    )
    duplicate_admission_second = Task6GoldenEvaluationInput(
        example=duplicate_admission_second.example,
        observed=duplicate_admission_second.observed,
        admission=_accepted_admission(shared_attempt),
    )
    with pytest.raises(Task6GoldenEvaluationError, match="admission_duplicate"):
        aggregate_task6_golden_evaluations(
            evaluations=(first, duplicate_admission_second, *remaining),
        )

    duplicate_trace_second = _replace_observed(
        second,
        source_trace_id=first.observed.source_trace_id,
    )
    with pytest.raises(Task6GoldenEvaluationError, match="trace_duplicate"):
        aggregate_task6_golden_evaluations(
            evaluations=(first, duplicate_trace_second, *remaining),
        )


def test_observation_and_derived_result_are_closed(
    evaluation_inputs: tuple[Task6GoldenEvaluationInput, ...],
) -> None:
    happy = evaluation_inputs[0]
    with pytest.raises(ValidationError):
        Task6ObservedExecution(
            **happy.observed.model_dump(mode="python", warnings="none"),
            raw_document_text="must-not-be-accepted",
        )

    result = evaluate_task6_golden_case(
        example=happy.example,
        observed=happy.observed,
        admission=happy.admission,
    )
    with pytest.raises(ValidationError):
        Task6GoldenEvaluationResult.model_validate(
            {**result.model_dump(), "quality_pass": False}
        )
    with pytest.raises(ValidationError):
        Task6GoldenEvaluationResult.model_validate(
            {**result.model_dump(), "false_release": True}
        )


def test_evaluator_never_creates_a_network_connection(
    evaluation_inputs: tuple[Task6GoldenEvaluationInput, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Task 6C.1 attempted network access")

    monkeypatch.setattr(socket, "socket", fail_network)
    happy = evaluation_inputs[0]

    result = evaluate_task6_golden_case(
        example=happy.example,
        observed=happy.observed,
        admission=happy.admission,
    )

    assert result.evaluated_before_upload is True


def _live_run_of(
    evaluation_inputs: tuple[Task6GoldenEvaluationInput, ...],
    case_id: str,
) -> Task6GoldenEvaluationInput:
    return next(item for item in evaluation_inputs if item.observed.case_id == case_id)


def test_live_pass_rule_matches_scripted_pass_when_recovery_is_reached(
    evaluation_inputs: tuple[Task6GoldenEvaluationInput, ...],
) -> None:
    from financial_reviewer.evals.golden_evaluation import evaluate_task6_golden_case

    assessments = {}
    for item in evaluation_inputs:
        result = evaluate_task6_golden_case(
            example=item.example,
            observed=item.observed,
            admission=item.admission,
        )
        assessments[item.observed.case_id] = result.recovery_assessment
        assert result.live_quality_pass is result.quality_pass
        assert result.decision_check_pass == 1
    assert {
        case_id for case_id, value in assessments.items() if value == "matched"
    } == {"FDR-E2E-KNOWN-002", "FDR-E2E-KNOWN-003", "FDR-E2E-KNOWN-005"}


def test_live_run_without_injected_recovery_is_not_exercised_not_failed(
    evaluation_inputs: tuple[Task6GoldenEvaluationInput, ...],
) -> None:
    from financial_reviewer.evals.golden_dataset import Task6NoFailureLineage
    from financial_reviewer.evals.golden_evaluation import evaluate_task6_golden_case

    item = _live_run_of(evaluation_inputs, "FDR-E2E-KNOWN-002")
    ideal = item.example.outputs.ideal_counts
    values = ideal.model_dump(mode="python")
    values["agent2_invalid_decisions"] = 0
    values["agent2_model_decisions"] = ideal.agent2_model_decisions - 1
    live = _replace_observed(
        item,
        failure_lineage=Task6NoFailureLineage(),
        counts=type(ideal).model_validate(values),
    )

    result = evaluate_task6_golden_case(
        example=live.example,
        observed=live.observed,
        admission=live.admission,
    )

    assert result.recovery_assessment == "not_exercised"
    assert result.quality_pass is False
    assert result.decision_check_pass == 1
    assert result.live_quality_pass is True


def test_live_pass_rule_still_fails_a_wrong_decision_on_a_recovery_label(
    evaluation_inputs: tuple[Task6GoldenEvaluationInput, ...],
) -> None:
    from financial_reviewer.evals.golden_dataset import Task6NoFailureLineage
    from financial_reviewer.evals.golden_evaluation import evaluate_task6_golden_case

    item = _live_run_of(evaluation_inputs, "FDR-E2E-KNOWN-002")
    ideal = item.example.outputs.ideal_counts
    values = ideal.model_dump(mode="python")
    values["agent2_invalid_decisions"] = 0
    values["agent2_model_decisions"] = ideal.agent2_model_decisions - 1
    live = _replace_observed(
        item,
        failure_lineage=Task6NoFailureLineage(),
        counts=type(ideal).model_validate(values),
        document_types=("pay_stub",),
    )

    result = evaluate_task6_golden_case(
        example=live.example,
        observed=live.observed,
        admission=live.admission,
    )

    assert result.decision_check_pass == 0
    assert result.live_quality_pass is False
