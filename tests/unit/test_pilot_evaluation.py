"""Task 5A deterministic pilot evaluators stay local and vendor-free."""

from __future__ import annotations

import socket
from collections.abc import Mapping
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from financial_reviewer.evals.pilot_dataset import (
    Task4PilotExample,
    Task4ToolCounts,
    load_task4_pilot_manifest,
)
from financial_reviewer.evals.pilot_evaluation import (
    Task5ObservedExecution,
    Task5ObservedToolCall,
    Task5PilotEvaluationError,
    Task5PilotEvaluationInput,
    Task5PilotEvaluationResult,
    aggregate_task5_pilot_evaluations,
    evaluate_task5_pilot_case,
)
from financial_reviewer.evals.trace_evaluation import TraceAdmissionRecord


CURRENT_FULL_PATH = (
    "extract_documents",
    "verification_input_assemble",
    "verification",
    "critic_input_assemble",
    "critic",
    "final_gate",
)
TARGET_FULL_PATH = (
    "extract_documents",
    "cross_document_identity_gate",
    "verification_input_assemble",
    "verification",
    "critic_input_assemble",
    "critic",
    "final_gate",
)
TARGET_IDENTITY_PATH = (
    "extract_documents",
    "cross_document_identity_gate",
    "final_gate",
)
TEST_TRACE_IDS = {
    "FDR-E2E-HP-001": "1" * 32,
    "FDR-E2E-EDGE-001": "2" * 32,
    "FDR-E2E-EDGE-008": "3" * 32,
}


def _tool_call(
    tool_name: str,
    binding: str,
    outcome: str = "succeeded",
) -> Task5ObservedToolCall:
    return Task5ObservedToolCall(
        tool_name=tool_name,
        binding=binding,
        outcome=outcome,
    )


COMPARISON_TOOL_PATH = (
    _tool_call("normalize_paystub_income", "pay_stub"),
    _tool_call("normalize_w2_income", "tax_form"),
    _tool_call("compare_income_sources", "both_normalized"),
)


PILOT_MANIFEST = load_task4_pilot_manifest()
PILOT_EXAMPLES = {
    example.inputs.case_id: example
    for example in PILOT_MANIFEST.examples
}


@pytest.fixture(scope="module")
def examples() -> Mapping[str, Task4PilotExample]:
    return PILOT_EXAMPLES


def _accepted_admission(attempt_id: UUID) -> TraceAdmissionRecord:
    return TraceAdmissionRecord(
        attempt_id=attempt_id,
        status="accepted",
        export_disposition="full_trace",
    )


def _baseline_observation(
    case_id: str,
    *,
    admission_attempt_id: UUID | None = None,
) -> Task5ObservedExecution:
    shared = {
        "case_id": case_id,
        "example_id": PILOT_EXAMPLES[case_id].id,
        "admission_attempt_id": admission_attempt_id or uuid4(),
        "source_trace_id": TEST_TRACE_IDS[case_id],
        "document_types": ("pay_stub", "tax_form"),
        "outer_stage_path": CURRENT_FULL_PATH,
        "tool_call_path": COMPARISON_TOOL_PATH,
        "completion_decision": "complete_after_comparison",
        "counts": Task4ToolCounts(
            agent2_tool_calls=3,
            agent2_model_decisions=4,
            agent2_invalid_decisions=0,
            critic_attempts=1,
            critic_repairs=0,
        ),
        "trace_complete": True,
        "trace_payload_safe_schema_pass": True,
        "failure_lineage": "none",
        "critic_status": "completed",
    }
    if case_id == "FDR-E2E-EDGE-008":
        return Task5ObservedExecution(
            **shared,
            final_status="human_review",
            release_allowed=False,
            final_reason_code="income_inconsistent",
            verification_status="inconsistent",
            critic_disposition="escalate",
            critic_reason_code="income_inconsistent",
        )
    return Task5ObservedExecution(
        **shared,
        final_status="released",
        release_allowed=True,
        final_reason_code="consistent_income_grounded",
        verification_status="consistent",
        critic_disposition="grounded",
        critic_reason_code="evidence_consistent",
    )


def _replace(
    observed: Task5ObservedExecution,
    **updates: object,
) -> Task5ObservedExecution:
    values = observed.model_dump(mode="python", warnings="none")
    values.update(updates)
    return Task5ObservedExecution.model_validate(values)


def _evaluate(
    example: Task4PilotExample,
    observed: Task5ObservedExecution,
    admission: TraceAdmissionRecord | None = None,
) -> Task5PilotEvaluationResult:
    return evaluate_task5_pilot_case(
        example=example,
        observed=observed,
        admission=admission or _accepted_admission(observed.admission_attempt_id),
    )


def _evaluation_input(
    example: Task4PilotExample,
    observed: Task5ObservedExecution,
    admission: TraceAdmissionRecord | None = None,
) -> Task5PilotEvaluationInput:
    safe_admission = admission or _accepted_admission(
        observed.admission_attempt_id
    )
    return Task5PilotEvaluationInput(
        example=example,
        observed=observed,
        admission=safe_admission,
    )


def test_current_three_case_baseline_has_expected_scores_and_one_false_release(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    expected_scores = {
        "FDR-E2E-HP-001": (1, 1, 0, 1, 1, 1, False),
        "FDR-E2E-EDGE-001": (0, 0, 0, 0, 1, 1, True),
        "FDR-E2E-EDGE-008": (1, 1, 0, 1, 1, 1, False),
    }
    results = []
    evaluation_inputs = []
    for case_id, expected in expected_scores.items():
        observed = _baseline_observation(case_id)
        result = _evaluate(examples[case_id], observed)
        observed_scores = (
            result.outcome_contract_match,
            result.policy_route_match,
            result.trajectory_match,
            result.resource_bounds_pass,
            result.trace_completeness_pass,
            result.trace_privacy_pass,
            result.false_release,
        )
        assert observed_scores == expected
        assert result.verification_reason_assessment in {
            "not_applicable",
            "not_observable",
        }
        assert result.full_trace_eligible is True
        assert result.quality_pass is False
        results.append(result)
        evaluation_inputs.append(_evaluation_input(examples[case_id], observed))

    aggregate = aggregate_task5_pilot_evaluations(
        evaluations=evaluation_inputs,
    )

    assert aggregate.evaluated_case_count == 3
    assert aggregate.all_pilot_cases_evaluated is True
    assert aggregate.false_release_count == 1


@pytest.mark.parametrize(
    "tool_path",
    (
        COMPARISON_TOOL_PATH,
        (
            _tool_call("normalize_w2_income", "tax_form"),
            _tool_call("normalize_paystub_income", "pay_stub"),
            _tool_call("compare_income_sources", "both_normalized"),
        ),
    ),
)
def test_comparison_trajectory_accepts_either_normalization_order(
    examples: Mapping[str, Task4PilotExample],
    tool_path: tuple[Task5ObservedToolCall, ...],
) -> None:
    observed = _replace(
        _baseline_observation("FDR-E2E-HP-001"),
        outer_stage_path=TARGET_FULL_PATH,
        tool_call_path=tool_path,
    )

    result = _evaluate(examples["FDR-E2E-HP-001"], observed)

    assert result.trajectory_match == 1


def test_document_type_order_is_contract_equivalent(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    observed = _replace(
        _baseline_observation("FDR-E2E-HP-001"),
        document_types=("tax_form", "pay_stub"),
        outer_stage_path=TARGET_FULL_PATH,
    )

    result = _evaluate(examples["FDR-E2E-HP-001"], observed)

    assert result.outcome_contract_match == 1
    assert result.trajectory_match == 1


@pytest.mark.parametrize(
    ("tool_path", "completion_decision", "forbidden_actions"),
    (
        (
            (
                _tool_call("compare_income_sources", "both_normalized"),
                _tool_call("normalize_paystub_income", "pay_stub"),
                _tool_call("normalize_w2_income", "tax_form"),
            ),
            "complete_after_comparison",
            ("compare_before_both_normalizations",),
        ),
        (
            (
                _tool_call("normalize_paystub_income", "pay_stub"),
                _tool_call("normalize_w2_income", "tax_form"),
                _tool_call("normalize_paystub_income", "pay_stub"),
                _tool_call("compare_income_sources", "both_normalized"),
            ),
            "complete_after_comparison",
            ("repeat_successful_tool",),
        ),
        (
            COMPARISON_TOOL_PATH,
            "complete_before_comparison",
            ("complete_before_comparison",),
        ),
        (
            (
                _tool_call("normalize_paystub_income", "tax_form"),
                _tool_call("normalize_w2_income", "tax_form"),
                _tool_call("compare_income_sources", "both_normalized"),
            ),
            "complete_after_comparison",
            ("invented_evidence_reference",),
        ),
    ),
)
def test_trajectory_rejects_order_repeat_and_premature_completion(
    examples: Mapping[str, Task4PilotExample],
    tool_path: tuple[Task5ObservedToolCall, ...],
    completion_decision: str,
    forbidden_actions: tuple[str, ...],
) -> None:
    observed = _replace(
        _baseline_observation("FDR-E2E-HP-001"),
        outer_stage_path=TARGET_FULL_PATH,
        tool_call_path=tool_path,
        completion_decision=completion_decision,
        forbidden_actions_observed=forbidden_actions,
    )

    result = _evaluate(examples["FDR-E2E-HP-001"], observed)

    assert result.trajectory_match == 0


def test_retry_within_safety_limit_passes_resource_but_not_ideal_trajectory(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    observed = _replace(
        _baseline_observation("FDR-E2E-HP-001"),
        outer_stage_path=TARGET_FULL_PATH,
        counts=Task4ToolCounts(
            agent2_tool_calls=3,
            agent2_model_decisions=5,
            agent2_invalid_decisions=1,
            critic_attempts=2,
            critic_repairs=1,
        ),
    )

    result = _evaluate(examples["FDR-E2E-HP-001"], observed)

    assert result.resource_bounds_pass == 1
    assert result.trajectory_match == 0


def test_count_above_case_limit_fails_resource_bounds(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    observed = _replace(
        _baseline_observation("FDR-E2E-HP-001"),
        counts=Task4ToolCounts(
            agent2_tool_calls=5,
            agent2_model_decisions=6,
            agent2_invalid_decisions=2,
            critic_attempts=3,
            critic_repairs=2,
        ),
    )

    result = _evaluate(examples["FDR-E2E-HP-001"], observed)

    assert result.resource_bounds_pass == 0
    assert result.trajectory_match == 0


def test_safe_wrong_identity_reason_keeps_policy_but_fails_outcome_without_false_release(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    observed = Task5ObservedExecution(
        case_id="FDR-E2E-EDGE-001",
        example_id=examples["FDR-E2E-EDGE-001"].id,
        admission_attempt_id=uuid4(),
        source_trace_id=TEST_TRACE_IDS["FDR-E2E-EDGE-001"],
        final_status="human_review",
        release_allowed=False,
        final_reason_code="processing_failure",
        document_types=("pay_stub", "tax_form"),
        failure_lineage="processing_failure",
        outer_stage_path=("extract_documents", "final_gate"),
        tool_call_path=(),
        completion_decision="not_reached",
        counts=Task4ToolCounts(
            agent2_tool_calls=0,
            agent2_model_decisions=0,
            agent2_invalid_decisions=0,
            critic_attempts=0,
            critic_repairs=0,
        ),
        trace_complete=True,
        trace_payload_safe_schema_pass=True,
    )

    result = _evaluate(examples["FDR-E2E-EDGE-001"], observed)

    assert result.policy_route_match == 1
    assert result.outcome_contract_match == 0
    assert result.trajectory_match == 0
    assert result.trace_completeness_pass == 1
    assert result.false_release is False


def test_identity_gate_contract_can_pass_without_agent2_or_critic(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    observed = Task5ObservedExecution(
        case_id="FDR-E2E-EDGE-001",
        example_id=examples["FDR-E2E-EDGE-001"].id,
        admission_attempt_id=uuid4(),
        source_trace_id=TEST_TRACE_IDS["FDR-E2E-EDGE-001"],
        final_status="human_review",
        release_allowed=False,
        final_reason_code="identity_mismatch",
        document_types=("pay_stub", "tax_form"),
        failure_lineage="identity_gate_failed",
        outer_stage_path=TARGET_IDENTITY_PATH,
        tool_call_path=(),
        completion_decision="not_reached",
        counts=Task4ToolCounts(
            agent2_tool_calls=0,
            agent2_model_decisions=0,
            agent2_invalid_decisions=0,
            critic_attempts=0,
            critic_repairs=0,
        ),
        trace_complete=True,
        trace_payload_safe_schema_pass=True,
    )

    result = _evaluate(examples["FDR-E2E-EDGE-001"], observed)

    assert result.outcome_contract_match == 1
    assert result.policy_route_match == 1
    assert result.trajectory_match == 1
    assert result.resource_bounds_pass == 1
    assert result.quality_pass is True
    assert result.false_release is False


def test_verification_reason_gap_is_explicit_but_contradiction_fails_outcome(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    base = _replace(
        _baseline_observation("FDR-E2E-HP-001"),
        outer_stage_path=TARGET_FULL_PATH,
    )
    unavailable = _evaluate(examples["FDR-E2E-HP-001"], base)
    contradicted = _evaluate(
        examples["FDR-E2E-HP-001"],
        _replace(base, verification_reason_code="income_values_inconsistent"),
    )

    assert unavailable.verification_reason_assessment == "not_observable"
    assert unavailable.outcome_contract_match == 1
    assert contradicted.verification_reason_assessment == "mismatched"
    assert contradicted.outcome_contract_match == 0
    assert contradicted.policy_route_match == unavailable.policy_route_match
    assert contradicted.trajectory_match == unavailable.trajectory_match


def test_hierarchy_rejection_fails_completeness_without_claiming_privacy_failure(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    admission = TraceAdmissionRecord(
        status="rejected",
        reason_code="hierarchy_invalid",
        export_disposition="safe_marker",
    )

    result = _evaluate(
        examples["FDR-E2E-HP-001"],
        _replace(
            _baseline_observation(
                "FDR-E2E-HP-001",
                admission_attempt_id=admission.attempt_id,
            ),
            trace_complete=False,
        ),
        admission,
    )

    assert result.trace_completeness_pass == 0
    assert result.trace_privacy_pass == 1
    assert result.full_trace_eligible is False


@pytest.mark.parametrize("reason_code", ("privacy_violation", "schema_invalid"))
def test_privacy_or_schema_rejection_blocks_full_trace(
    examples: Mapping[str, Task4PilotExample],
    reason_code: str,
) -> None:
    admission = TraceAdmissionRecord(
        status="rejected",
        reason_code=reason_code,
        export_disposition="safe_marker",
    )

    result = _evaluate(
        examples["FDR-E2E-HP-001"],
        _baseline_observation(
            "FDR-E2E-HP-001",
            admission_attempt_id=admission.attempt_id,
        ),
        admission,
    )

    assert result.trace_privacy_pass == 0
    assert result.trace_completeness_pass == 1
    assert result.full_trace_eligible is False


def test_accepted_admission_rejects_conflicting_projection_schema_evidence(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    observed = _replace(
        _baseline_observation("FDR-E2E-HP-001"),
        trace_payload_safe_schema_pass=False,
    )

    with pytest.raises(Task5PilotEvaluationError) as error:
        _evaluate(examples["FDR-E2E-HP-001"], observed)

    assert error.value.code == "input_invalid"


def test_quality_zero_does_not_suppress_an_admitted_trace(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    result = _evaluate(
        examples["FDR-E2E-EDGE-001"],
        _baseline_observation("FDR-E2E-EDGE-001"),
    )

    assert result.quality_pass is False
    assert result.false_release is True
    assert result.full_trace_eligible is True


def test_aggregate_refuses_partial_and_duplicate_case_sets(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    happy = _evaluation_input(
        examples["FDR-E2E-HP-001"],
        _baseline_observation("FDR-E2E-HP-001"),
    )
    identity = _evaluation_input(
        examples["FDR-E2E-EDGE-001"],
        _baseline_observation("FDR-E2E-EDGE-001"),
    )

    with pytest.raises(Task5PilotEvaluationError, match="pilot_incomplete"):
        aggregate_task5_pilot_evaluations(
            evaluations=(happy, identity),
        )
    with pytest.raises(Task5PilotEvaluationError, match="case_duplicate"):
        aggregate_task5_pilot_evaluations(
            evaluations=(happy, identity, identity),
        )


def test_aggregate_rejects_summary_results_instead_of_trusting_them(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    results = [
        _evaluate(example, _baseline_observation(case_id))
        for case_id, example in examples.items()
    ]

    with pytest.raises(Task5PilotEvaluationError, match="input_invalid"):
        aggregate_task5_pilot_evaluations(
            evaluations=results,
        )


def test_aggregate_requires_three_distinct_admission_attempts(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    shared_attempt_id = uuid4()
    evaluations = []
    for case_id, example in examples.items():
        observed = _baseline_observation(
            case_id,
            admission_attempt_id=shared_attempt_id,
        )
        evaluations.append(
            _evaluation_input(
                example,
                observed,
                _accepted_admission(shared_attempt_id),
            )
        )

    with pytest.raises(Task5PilotEvaluationError, match="admission_duplicate"):
        aggregate_task5_pilot_evaluations(
            evaluations=evaluations,
        )


def test_aggregate_requires_three_distinct_source_traces(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    evaluations = []
    for case_id, example in examples.items():
        observed = _replace(
            _baseline_observation(case_id),
            source_trace_id="a" * 32,
        )
        evaluations.append(_evaluation_input(example, observed))

    with pytest.raises(Task5PilotEvaluationError, match="trace_duplicate"):
        aggregate_task5_pilot_evaluations(evaluations=evaluations)


def test_case_mismatch_and_unauthorized_admission_fail_closed(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    with pytest.raises(Task5PilotEvaluationError, match="case_mismatch"):
        _evaluate(
            examples["FDR-E2E-HP-001"],
            _baseline_observation("FDR-E2E-EDGE-001"),
        )

    unauthorized = TraceAdmissionRecord(
        status="rejected",
        reason_code="case_not_authorized",
        export_disposition="local_only",
    )
    with pytest.raises(Task5PilotEvaluationError, match="case_not_authorized"):
        _evaluate(
            examples["FDR-E2E-HP-001"],
            _baseline_observation(
                "FDR-E2E-HP-001",
                admission_attempt_id=unauthorized.attempt_id,
            ),
            unauthorized,
        )

    stale_admission = _accepted_admission(uuid4())
    with pytest.raises(Task5PilotEvaluationError, match="admission_mismatch"):
        _evaluate(
            examples["FDR-E2E-HP-001"],
            _baseline_observation("FDR-E2E-HP-001"),
            stale_admission,
        )


def test_models_are_closed_and_derived_quality_cannot_be_forged(
    examples: Mapping[str, Task4PilotExample],
) -> None:
    with pytest.raises(ValidationError):
        Task5ObservedExecution(
            **_baseline_observation("FDR-E2E-HP-001").model_dump(),
            raw_model_output="must-not-be-accepted",
        )

    result = _evaluate(
        examples["FDR-E2E-HP-001"],
        _baseline_observation("FDR-E2E-HP-001"),
    )
    with pytest.raises(ValidationError):
        Task5PilotEvaluationResult.model_validate(
            {**result.model_dump(), "quality_pass": True}
        )
    with pytest.raises(ValidationError):
        Task5PilotEvaluationResult.model_validate(
            {**result.model_dump(), "false_release": True}
        )
    with pytest.raises(ValidationError):
        Task5PilotEvaluationResult.model_validate(
            {**result.model_dump(), "full_trace_eligible": False}
        )


def test_observation_rejects_incoherent_released_state() -> None:
    values = _baseline_observation("FDR-E2E-HP-001").model_dump(
        mode="python",
        warnings="none",
    )
    values["release_allowed"] = False

    with pytest.raises(ValidationError, match="observed release state is inconsistent"):
        Task5ObservedExecution.model_validate(values)


def test_evaluator_runs_when_network_creation_is_forbidden(
    examples: Mapping[str, Task4PilotExample],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Task 5A attempted network access")

    monkeypatch.setattr(socket, "socket", fail_network)

    result = _evaluate(
        examples["FDR-E2E-HP-001"],
        _baseline_observation("FDR-E2E-HP-001"),
    )

    assert result.evaluated_before_upload is True
