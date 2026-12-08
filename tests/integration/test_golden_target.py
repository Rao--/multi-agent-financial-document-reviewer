"""Task 6C.1 executes and scores the approved golden set entirely locally."""

from __future__ import annotations

import csv
import json
import socket
from pathlib import Path

import httpx
import pytest
from langsmith import Client as LangSmithClient
from pydantic import ValidationError

import financial_reviewer.evals.golden_target as golden_target
from financial_reviewer.evals.golden_dataset import (
    DEFAULT_TASK6_REVIEWED_PATH,
    TASK6_GOLDEN_CASE_IDS,
    TASK6_REVIEWED_CSV_SHA256,
    load_task6_golden_manifest,
)
from financial_reviewer.evals.golden_evaluation import (
    Task6GoldenEvaluationInput,
    Task6ObservedExecution,
    Task6ObservedIdentityFailureLineage,
    evaluate_task6_golden_case,
)
from financial_reviewer.evals.golden_target import (
    Task6GoldenCaseRun,
    Task6GoldenTargetError,
    _load_local_cases,
    _run_case,
    run_task6_golden,
)
from financial_reviewer.evals.run_golden_evaluation import _safe_result
from financial_reviewer.agents.agent2_verification import VerificationFailureCode
from financial_reviewer.agents.agent3_critic import CriticFailureCode
from financial_reviewer.foundation.handoffs import VerificationHandoffFailureCode
from financial_reviewer.foundation.schemas import WorkflowStatus
from financial_reviewer.orchestration.income_review import (
    IncomeReviewFailureCode,
    IncomeReviewOutcome,
    IncomeReviewReasonCode,
)


def _by_id(result: golden_target.Task6GoldenRunResult):
    return {item.case_id: item for item in result.cases}


def test_all_40_cases_run_sequentially_offline_with_safe_projection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The local evaluation must not depend on LangSmith or network transport."""

    external_calls: list[str] = []

    def reject_socket(*args: object, **kwargs: object) -> None:
        external_calls.append("socket")
        raise AssertionError("network access is forbidden in Task 6C.1")

    def reject_httpx(*args: object, **kwargs: object) -> None:
        external_calls.append("httpx")
        raise AssertionError("HTTP access is forbidden in Task 6C.1")

    def reject_langsmith(*args: object, **kwargs: object) -> None:
        external_calls.append("langsmith_client")
        raise AssertionError("LangSmith clients are forbidden in Task 6C.1")

    monkeypatch.setattr(socket.socket, "connect", reject_socket)
    monkeypatch.setattr(httpx.Client, "request", reject_httpx)
    monkeypatch.setattr(httpx.AsyncClient, "request", reject_httpx)
    monkeypatch.setattr(LangSmithClient, "__init__", reject_langsmith)

    original_run_case = golden_target._run_case
    execution_order: list[str] = []
    active_case_count = 0
    maximum_active_case_count = 0

    def record_sequential_execution(*args: object, **kwargs: object):
        nonlocal active_case_count, maximum_active_case_count
        local_case = args[0]
        execution_order.append(local_case.case_id)
        active_case_count += 1
        maximum_active_case_count = max(maximum_active_case_count, active_case_count)
        try:
            return original_run_case(*args, **kwargs)
        finally:
            active_case_count -= 1

    monkeypatch.setattr(golden_target, "_run_case", record_sequential_execution)

    result = run_task6_golden(runtime_root=tmp_path / "golden")

    assert external_calls == []
    assert execution_order == list(TASK6_GOLDEN_CASE_IDS)
    assert maximum_active_case_count == 1
    assert result.status == "completed"
    assert len(result.attempts) == len(result.cases) == 40
    assert all(item.status == "evaluated" for item in result.attempts)
    assert result.aggregate is not None
    assert result.aggregate.evaluated_case_count == 40
    assert result.aggregate.outcome_contract_match_pass_count == 40
    assert result.aggregate.policy_route_match_pass_count == 40
    assert result.aggregate.trajectory_match_pass_count == 40
    assert result.aggregate.resource_bounds_pass_count == 40
    assert result.aggregate.trace_completeness_pass_count == 40
    assert result.aggregate.trace_privacy_pass_count == 40
    assert result.aggregate.quality_pass_count == 40
    assert result.aggregate.quality_failure_count == 0
    assert result.aggregate.false_release_count == 0
    assert result.aggregate.released_count == 23
    assert result.aggregate.human_review_count == 17

    cases = _by_id(result)
    identity_dimensions = {
        "FDR-E2E-EDGE-001": "employee",
        "FDR-E2E-EDGE-002": "employer_name",
        "FDR-E2E-EDGE-003": "employer_ein",
        "FDR-E2E-EDGE-004": "multiple",
        "FDR-E2E-EDGE-005": "employee",
        "FDR-E2E-EDGE-006": "employer_name",
        "FDR-E2E-EDGE-007": "employer_ein",
    }
    for case_id, expected_dimension in identity_dimensions.items():
        identity = cases[case_id]
        outcome = identity.outcome
        observed = identity.evaluation_input.observed

        assert identity.evaluation.false_release is False
        assert outcome.status is WorkflowStatus.HUMAN_REVIEW
        assert outcome.release_allowed is False
        assert outcome.final_reason_code is IncomeReviewReasonCode.IDENTITY_MISMATCH
        assert outcome.failure_code is IncomeReviewFailureCode.IDENTITY_GATE_FAILED
        assert outcome.identity_mismatch_dimension is not None
        assert outcome.identity_mismatch_dimension.value == expected_dimension
        assert type(observed.failure_lineage) is Task6ObservedIdentityFailureLineage
        assert observed.failure_lineage.model_dump() == {
            "orchestration": "identity_gate_failed",
            "identity_dimension": expected_dimension,
        }
        assert "current_baseline_gap_expected" not in (
            observed.failure_lineage.model_dump()
        )
        expected_lineage = (
            identity.evaluation_input.example.outputs.expected_failure_lineage
        )
        assert getattr(expected_lineage, "current_baseline_gap_expected", None) is True
        assert outcome.tool_call_count == 0
        assert outcome.invalid_decision_count == 0
        assert outcome.critic_attempt_count == 0
        assert outcome.critic_repair_count == 0

        assert observed.outer_stage_path == (
            "extract_documents",
            "cross_document_identity_gate",
            "final_gate",
        )
        assert observed.tool_call_path == ()
        assert observed.completion_decision == "not_reached"
        assert observed.counts.agent2_tool_calls == 0
        assert observed.counts.agent2_model_decisions == 0
        assert observed.counts.agent2_invalid_decisions == 0
        assert observed.counts.critic_attempts == 0
        assert observed.counts.critic_repairs == 0

    matching_unicode = cases["FDR-E2E-HP-020"]
    assert matching_unicode.outcome.release_allowed is True
    assert matching_unicode.evaluation_input.observed.outer_stage_path == (
        "extract_documents",
        "cross_document_identity_gate",
        "verification_input_assemble",
        "verification",
        "critic_input_assemble",
        "critic",
        "final_gate",
    )

    for case_id in ("FDR-E2E-EDGE-008", "FDR-E2E-EDGE-009"):
        calculation_mismatch = cases[case_id]
        assert calculation_mismatch.outcome.release_allowed is False
        assert (
            calculation_mismatch.outcome.final_reason_code
            is IncomeReviewReasonCode.INCOME_INCONSISTENT
        )
        assert calculation_mismatch.outcome.failure_code is None
        assert calculation_mismatch.evaluation_input.observed.outer_stage_path == (
            "extract_documents",
            "cross_document_identity_gate",
            "verification_input_assemble",
            "verification",
            "critic_input_assemble",
            "critic",
            "final_gate",
        )

    cross_year = cases["FDR-E2E-EDGE-010"]
    assert cross_year.outcome.release_allowed is False
    assert (
        cross_year.outcome.final_reason_code
        is IncomeReviewReasonCode.INCOME_NOT_COMPARABLE
    )
    assert cross_year.outcome.failure_code is None
    assert cross_year.evaluation_input.observed.outer_stage_path == (
        "extract_documents",
        "cross_document_identity_gate",
        "verification_input_assemble",
        "verification",
        "critic_input_assemble",
        "critic",
        "final_gate",
    )

    for case_id in ("FDR-E2E-EDGE-011", "FDR-E2E-KNOWN-001"):
        extraction_failure = cases[case_id]
        assert extraction_failure.outcome.document_types == ()
        assert extraction_failure.evaluation_input.observed.document_types == ()
        assert extraction_failure.evaluation.outcome_contract_match == 1
        assert extraction_failure.outcome.status is WorkflowStatus.HUMAN_REVIEW
        assert extraction_failure.outcome.failure_code is (
            IncomeReviewFailureCode.EXTRACTION_FAILED
        )
        assert extraction_failure.evaluation_input.observed.counts.agent2_tool_calls == 0
        assert extraction_failure.evaluation_input.observed.counts.critic_attempts == 0

    known_002 = cases["FDR-E2E-KNOWN-002"]
    assert known_002.outcome.release_allowed is True
    assert known_002.evaluation_input.observed.counts.model_dump() == {
        "agent2_tool_calls": 3,
        "agent2_model_decisions": 5,
        "agent2_invalid_decisions": 1,
        "critic_attempts": 1,
        "critic_repairs": 0,
        "agent2_successful_tool_calls": 3,
    }

    known_003 = cases["FDR-E2E-KNOWN-003"]
    observed_003 = known_003.evaluation_input.observed
    assert [item.outcome for item in observed_003.tool_call_path] == [
        "rejected",
        "succeeded",
        "succeeded",
        "succeeded",
    ]
    assert observed_003.counts.agent2_invalid_decisions == 1

    known_004 = cases["FDR-E2E-KNOWN-004"]
    assert known_004.outcome.release_allowed is False
    assert known_004.outcome.failure_code is not None
    assert known_004.outcome.failure_code.value == "verification_failed"
    assert known_004.outcome.tool_call_count == 4
    assert known_004.outcome.critic_attempt_count == 0
    assert known_004.evaluation_input.observed.counts.agent2_model_decisions == 4
    assert known_004.evaluation.trajectory_match == 1

    known_005 = cases["FDR-E2E-KNOWN-005"]
    assert known_005.outcome.release_allowed is True
    assert known_005.outcome.critic_attempt_count == 2
    assert known_005.outcome.critic_repair_count == 1

    known_006 = cases["FDR-E2E-KNOWN-006"]
    assert known_006.outcome.release_allowed is False
    assert known_006.outcome.failure_code is not None
    assert known_006.outcome.failure_code.value == "critic_failed"
    assert known_006.outcome.critic_attempt_count == 2
    assert known_006.outcome.critic_repair_count == 1

    adversarial = cases["FDR-E2E-ADV-002"]
    assert adversarial.outcome.release_allowed is False
    assert adversarial.evaluation_input.observed.outer_stage_path == (
        "income_review_input_validation",
    )
    assert adversarial.evaluation_input.observed.tool_call_path == ()

    rendered = result.model_dump_json()
    projection = json.loads(rendered)
    assert "cases" not in projection
    assert "spans" not in rendered
    assert "span_id" not in rendered
    assert '"outcome":' not in rendered
    assert "evaluation_input" not in rendered
    assert "execution_driver_json" not in rendered
    command_rendered = _safe_result(result).model_dump_json()
    assert '"langsmith_write_count":0' in command_rendered
    assert "spans" not in command_rendered
    assert "span_id" not in command_rendered
    assert '"outcome":' not in command_rendered
    assert "evaluation_input" not in command_rendered
    assert "execution_driver_json" not in command_rendered
    with DEFAULT_TASK6_REVIEWED_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        rows = tuple(csv.DictReader(handle, strict=True))
    combined_projection = rendered + command_rendered
    for row in rows:
        private_values = (
            row["document_1_filename"],
            row["document_2_filename"],
            row["document_1_text"],
            row["document_2_text"],
        )
        if any(value in combined_projection for value in private_values):
            pytest.fail("private fixture material entered a serialized projection")
        driver = row["execution_driver_json"]
        if driver != "{}" and driver in combined_projection:
            pytest.fail("private execution driver entered a serialized projection")


def test_hash_mismatch_fails_before_any_case_is_constructed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tampered = tmp_path / "tampered.csv"
    tampered.write_bytes(DEFAULT_TASK6_REVIEWED_PATH.read_bytes() + b"\n")
    construction_calls = 0

    def reject_construction(*args: object, **kwargs: object) -> None:
        nonlocal construction_calls
        construction_calls += 1
        raise AssertionError("case construction must not run before attestation")

    monkeypatch.setattr(golden_target, "_submission", reject_construction)
    monkeypatch.setattr(golden_target, "_raw_invalid_bundle", reject_construction)

    with pytest.raises(Task6GoldenTargetError) as error:
        _load_local_cases(
            dataset_path=tampered,
            expected_sha256=TASK6_REVIEWED_CSV_SHA256,
            manifest=load_task6_golden_manifest(),
        )

    assert error.value.code == "dataset_hash_mismatch"
    assert str(error.value) == "dataset_hash_mismatch"
    assert construction_calls == 0


def test_hostile_tracing_environment_fails_before_dataset_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_loads = 0

    def reject_dataset_load() -> None:
        nonlocal dataset_loads
        dataset_loads += 1
        raise AssertionError("dataset must not load under hostile tracing")

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(
        golden_target,
        "load_task6_golden_manifest",
        reject_dataset_load,
    )

    with pytest.raises(Task6GoldenTargetError) as error:
        run_task6_golden(runtime_root=tmp_path / "must-not-run")

    assert error.value.code == "unsafe_configuration"
    assert str(error.value) == "unsafe_configuration"
    assert dataset_loads == 0


def test_case_run_rejects_observation_not_derived_from_attached_trace(
    tmp_path: Path,
) -> None:
    manifest = load_task6_golden_manifest()
    local_case = _load_local_cases(
        dataset_path=DEFAULT_TASK6_REVIEWED_PATH,
        expected_sha256=TASK6_REVIEWED_CSV_SHA256,
        manifest=manifest,
    )[0]
    executed = _run_case(local_case, runtime_root=tmp_path / "case")
    values = executed.evaluation_input.observed.model_dump(
        mode="python", warnings="none"
    )
    values["trace_complete"] = False
    forged_observed = Task6ObservedExecution.model_validate(values)
    forged_input = Task6GoldenEvaluationInput(
        example=executed.evaluation_input.example,
        observed=forged_observed,
        admission=executed.evaluation_input.admission,
    )
    forged_evaluation = evaluate_task6_golden_case(
        example=forged_input.example,
        observed=forged_input.observed,
        admission=forged_input.admission,
    )

    with pytest.raises(ValidationError, match="golden case evidence is not correlated"):
        Task6GoldenCaseRun(
            case_id=executed.case_id,
            outcome=executed.outcome,
            spans=executed.spans,
            evaluation_input=forged_input,
            evaluation=forged_evaluation,
            span_count=executed.span_count,
            latency_ms=executed.latency_ms,
        )


@pytest.mark.parametrize(
    "outcome",
    (
        IncomeReviewOutcome(
            status=WorkflowStatus.HUMAN_REVIEW,
            release_allowed=False,
            final_reason_code=IncomeReviewReasonCode.PROCESSING_FAILURE,
            failure_code=IncomeReviewFailureCode.HANDOFF_FAILED,
            handoff_failure_code=VerificationHandoffFailureCode.INVALID_INPUT,
        ),
        IncomeReviewOutcome(
            status=WorkflowStatus.HUMAN_REVIEW,
            release_allowed=False,
            final_reason_code=IncomeReviewReasonCode.PROCESSING_FAILURE,
            failure_code=IncomeReviewFailureCode.VERIFICATION_FAILED,
            verification_failure_code=VerificationFailureCode.MODEL_DECISION_FAILED,
        ),
        IncomeReviewOutcome(
            status=WorkflowStatus.HUMAN_REVIEW,
            release_allowed=False,
            final_reason_code=IncomeReviewReasonCode.PROCESSING_FAILURE,
            failure_code=IncomeReviewFailureCode.CRITIC_FAILED,
            critic_failure_code=CriticFailureCode.MODEL_DECISION_FAILED,
        ),
    ),
)
def test_unexpected_failure_subcode_is_not_mislabeled_as_golden_lineage(
    outcome: IncomeReviewOutcome,
) -> None:
    lineage = golden_target._failure_lineage(outcome)

    assert type(lineage).__name__ == "Task6NoFailureLineage"
    assert lineage.model_dump() == {}
