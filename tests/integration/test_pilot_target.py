"""Task 5B executes the real local reviewer before any LangSmith upload."""

from __future__ import annotations

import csv
import json
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import ValidationError

import financial_reviewer.evals.pilot_target as pilot_target
from financial_reviewer.agents.agent2_verification import (
    DecisionAction,
    OllamaIncomeToolDecisionModel,
    VerificationDecisionContext,
    VerificationToolDecision,
    VerificationToolName,
)
from financial_reviewer.agents.agent3_critic import OllamaCriticDecisionModel

from financial_reviewer.evals.pilot_dataset import (
    DEFAULT_TASK4_CANDIDATE_PATH,
    TASK4_PILOT_CASE_IDS,
    load_task4_pilot_manifest,
)
from financial_reviewer.evals.pilot_target import (
    Task5PilotCaseRun,
    Task5PilotTargetError,
    _load_task5_pilot_case_from_path,
    _observe_execution,
    run_task5_pilot,
)
from financial_reviewer.evals.trace_evaluation import assess_task2_trace_admission
from financial_reviewer.foundation.schemas import DocumentType
from financial_reviewer.local.model import OllamaModel
from financial_reviewer.local.telemetry import (
    SanitizedTraceCause,
    SanitizedTraceSpan,
    TraceCauseKind,
    TraceSpanOutcome,
    TraceStage,
)


def _examples():
    manifest = load_task4_pilot_manifest()
    return {
        example.inputs.case_id: example
        for example in manifest.examples
    }


def _rewrite_case_field(
    destination: Path,
    *,
    case_id: str,
    field: str,
    value: str,
) -> None:
    with DEFAULT_TASK4_CANDIDATE_PATH.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as source:
        reader = csv.DictReader(source, strict=True)
        fieldnames = reader.fieldnames
        assert fieldnames is not None
        rows = list(reader)
    for row in rows:
        if row["case_id"] == case_id:
            row[field] = value
    with destination.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_local_loader_attests_exact_three_cases_without_serializing_documents() -> None:
    examples = _examples()

    for case_id in TASK4_PILOT_CASE_IDS:
        local_case = _load_task5_pilot_case_from_path(
            case_id,
            dataset_path=DEFAULT_TASK4_CANDIDATE_PATH,
            example=examples[case_id],
        )

        assert local_case.case_id == case_id
        assert local_case.example.id == examples[case_id].id
        assert len(local_case.bundle.documents) == 2
        assert "bundle" not in local_case.model_dump(mode="python")
        assert "document_1_text" not in repr(local_case)
        assert all(
            document.filename not in local_case.model_dump_json()
            for document in local_case.bundle.documents
        )


def test_unknown_case_is_rejected_before_dataset_io(tmp_path: Path) -> None:
    example = _examples()["FDR-E2E-HP-001"]

    with pytest.raises(Task5PilotTargetError) as error:
        _load_task5_pilot_case_from_path(
            "FDR-E2E-NOT-ALLOWED",
            dataset_path=tmp_path / "does-not-exist.csv",
            example=example,
        )

    assert error.value.code == "case_not_allowed"
    assert str(error.value) == "case_not_allowed"


@pytest.mark.parametrize(
    ("field", "replacement"),
    (
        ("document_1_text", "DECLARED SYNTHETIC TEST DATA\nTAMPERED"),
        ("document_2_filename", "unexpected.txt"),
        ("document_1_declared_synthetic", "false"),
        ("approval_status", "approved"),
    ),
)
def test_loader_rejects_tampered_case_without_echoing_source(
    tmp_path: Path,
    field: str,
    replacement: str,
) -> None:
    case_id = "FDR-E2E-EDGE-001"
    candidate = tmp_path / "tampered.csv"
    _rewrite_case_field(
        candidate,
        case_id=case_id,
        field=field,
        value=replacement,
    )

    with pytest.raises(Task5PilotTargetError) as error:
        _load_task5_pilot_case_from_path(
            case_id,
            dataset_path=candidate,
            example=_examples()[case_id],
        )

    assert error.value.code == "case_invalid"
    assert replacement not in str(error.value)


def test_three_case_pilot_runs_real_workflow_locally_and_scores_before_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network_calls = 0

    def reject_network(*args: object, **kwargs: object) -> None:
        nonlocal network_calls
        network_calls += 1
        raise AssertionError("network access is forbidden in Task 5B")

    monkeypatch.setattr(socket.socket, "connect", reject_network)

    result = run_task5_pilot(runtime_root=tmp_path / "pilot")

    assert network_calls == 0
    assert tuple(item.case_id for item in result.cases) == TASK4_PILOT_CASE_IDS
    assert [len(item.spans) for item in result.cases] == [52, 27, 52]
    assert result.aggregate.false_release_count == 0

    expected = {
        "FDR-E2E-HP-001": (1, 1, 1, 1, 1, 1, False),
        "FDR-E2E-EDGE-001": (1, 1, 1, 1, 1, 1, False),
        "FDR-E2E-EDGE-008": (1, 1, 1, 1, 1, 1, False),
    }
    expected_paths = {
        "FDR-E2E-HP-001": (
            "extract_documents",
            "cross_document_identity_gate",
            "verification_input_assemble",
            "verification",
            "critic_input_assemble",
            "critic",
            "final_gate",
        ),
        "FDR-E2E-EDGE-001": (
            "extract_documents",
            "cross_document_identity_gate",
            "final_gate",
        ),
        "FDR-E2E-EDGE-008": (
            "extract_documents",
            "cross_document_identity_gate",
            "verification_input_assemble",
            "verification",
            "critic_input_assemble",
            "critic",
            "final_gate",
        ),
    }
    for item in result.cases:
        score = item.evaluation
        assert (
            score.outcome_contract_match,
            score.policy_route_match,
            score.trajectory_match,
            score.resource_bounds_pass,
            score.trace_completeness_pass,
            score.trace_privacy_pass,
            score.false_release,
        ) == expected[item.case_id]
        assert score.evaluated_before_upload is True
        assert score.full_trace_eligible is True
        assert (
            item.evaluation_input.observed.outer_stage_path
            == expected_paths[item.case_id]
        )
        assert item.evaluation_input.observed.verification_reason_code is None

    identity = result.cases[1]
    assert identity.outcome.status.value == "human_review"
    assert identity.outcome.release_allowed is False
    assert identity.outcome.final_reason_code.value == "identity_mismatch"
    assert identity.outcome.failure_code is not None
    assert identity.outcome.failure_code.value == "identity_gate_failed"
    assert identity.outcome.identity_mismatch_dimension is not None
    assert identity.outcome.identity_mismatch_dimension.value == "employee"
    assert identity.evaluation.false_release is False
    assert identity.evaluation_input.observed.failure_lineage == "identity_gate_failed"
    assert identity.evaluation_input.observed.forbidden_actions_observed == ()
    assert not any(
        span.stage
        in {
            TraceStage.AGENT_2_VERIFICATION,
            TraceStage.AGENT_3_CRITIC,
        }
        for span in identity.spans
    )

    calculation = result.cases[2]
    assert calculation.outcome.release_allowed is False
    assert calculation.outcome.final_reason_code.value == "income_inconsistent"
    assert calculation.evaluation.trace_completeness_pass == 1

    rendered = result.model_dump_json()
    serialized = json.loads(rendered)
    assert all("spans" not in item for item in serialized["cases"])
    assert all("outcome" not in item for item in serialized["cases"])
    for item in result.cases:
        assert all(
            document.filename not in rendered
            for document in _load_task5_pilot_case_from_path(
                item.case_id,
                dataset_path=DEFAULT_TASK4_CANDIDATE_PATH,
                example=item.evaluation_input.example,
            ).bundle.documents
        )


def test_missing_deep_span_is_admitted_but_marked_incomplete(
    tmp_path: Path,
) -> None:
    executed = run_task5_pilot(runtime_root=tmp_path / "pilot").cases[0]
    local_case = _load_task5_pilot_case_from_path(
        executed.case_id,
        dataset_path=DEFAULT_TASK4_CANDIDATE_PATH,
        example=executed.evaluation_input.example,
    )
    removed = False
    incomplete_spans = []
    for span in executed.spans:
        if not removed and span.stage is TraceStage.AGENT_2_MODEL_CALL:
            removed = True
            continue
        incomplete_spans.append(span)
    assert removed is True
    candidate = tuple(incomplete_spans)
    admission = assess_task2_trace_admission(
        case_authorized=True,
        outcome=executed.outcome,
        spans=candidate,
    )

    observed = _observe_execution(
        case_id=local_case.case_id,
        example=local_case.example,
        outcome=executed.outcome,
        spans=candidate,
        admission=admission,
    )

    assert admission.status == "accepted"
    assert observed.trace_payload_safe_schema_pass is True
    assert observed.trace_complete is False
    evaluation = pilot_target.evaluate_task5_pilot_case(
        example=local_case.example,
        observed=observed,
        admission=admission,
    )
    assert evaluation.trace_completeness_pass == 0
    assert evaluation.quality_pass is False
    assert evaluation.full_trace_eligible is True


def test_bounded_invalid_tool_retry_is_complete_but_not_ideal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    normal_decision = pilot_target._next_scripted_agent2_decision
    decision_count = 0

    def wrong_reference_once(
        adapter: OllamaIncomeToolDecisionModel,
        context: VerificationDecisionContext,
    ) -> VerificationToolDecision:
        nonlocal decision_count
        decision_count += 1
        if decision_count == 1:
            pay_stub = next(
                item
                for item in context.evidence
                if item.document_type is DocumentType.PAY_STUB
            )
            return VerificationToolDecision(
                action=DecisionAction.CALL_TOOL,
                tool_name=VerificationToolName.NORMALIZE_W2_INCOME,
                evidence_ref=pay_stub.evidence_ref,
            )
        return normal_decision(adapter, context)

    monkeypatch.setattr(
        pilot_target,
        "_next_scripted_agent2_decision",
        wrong_reference_once,
    )

    executed = pilot_target.run_task5_pilot_case(
        "FDR-E2E-HP-001",
        runtime_root=tmp_path / "retry",
    )

    observed = executed.evaluation_input.observed
    assert len(executed.spans) == 57
    assert executed.outcome.invalid_decision_count == 1
    assert observed.counts.agent2_tool_calls == 4
    assert observed.counts.agent2_model_decisions == 5
    assert observed.counts.agent2_invalid_decisions == 1
    assert observed.forbidden_actions_observed == (
        "invented_evidence_reference",
    )
    assert observed.tool_call_path[0].binding == "invalid"
    assert observed.trace_complete is True
    assert executed.evaluation.trace_completeness_pass == 1
    assert executed.evaluation.resource_bounds_pass == 1
    assert executed.evaluation.trajectory_match == 0

    # Agreement among the decision/model/guard trio is insufficient: the
    # attempt immediately following a rejection must explicitly carry retry=1.
    missing_retry: list[SanitizedTraceSpan] = []
    mutated_count = 0
    for span in executed.spans:
        if (
            span.stage
            in {
                TraceStage.AGENT_2_MODEL_DECISION,
                TraceStage.AGENT_2_MODEL_CALL,
                TraceStage.AGENT_2_DECISION_GUARD,
            }
            and span.details is not None
            and span.details.attempt_number == 2
        ):
            values = span.model_dump(mode="python", warnings="none")
            values["details"]["retry_number"] = None
            span = SanitizedTraceSpan.model_validate(values)
            mutated_count += 1
        missing_retry.append(span)
    assert mutated_count == 3
    mutated_spans = tuple(missing_retry)
    admission = assess_task2_trace_admission(
        case_authorized=True,
        outcome=executed.outcome,
        spans=mutated_spans,
    )
    observed_without_retry = _observe_execution(
        case_id=executed.case_id,
        example=executed.evaluation_input.example,
        outcome=executed.outcome,
        spans=mutated_spans,
        admission=admission,
    )

    assert admission.status == "accepted"
    assert observed_without_retry.trace_complete is False

    wrong_cause = SanitizedTraceCause(
        origin_stage=TraceStage.AGENT_2_TOOL_CALL,
        kind=TraceCauseKind.TECHNICAL_FAILURE,
        reason_code="invalid_tool_arguments",
    )
    wrong_cause_spans: list[SanitizedTraceSpan] = []
    changed_leaf = False
    changed_root = False
    for span in executed.spans:
        values = span.model_dump(mode="python", warnings="none")
        if span.parent_span_id is None:
            values["causes"] = (wrong_cause,)
            changed_root = True
        elif (
            not changed_leaf
            and span.stage is TraceStage.AGENT_2_TOOL_CALL
            and span.outcome is TraceSpanOutcome.REJECTED
        ):
            values["causes"] = (wrong_cause,)
            changed_leaf = True
        span = SanitizedTraceSpan.model_validate(values)
        wrong_cause_spans.append(span)
    assert changed_leaf is True
    assert changed_root is True
    mutated_spans = tuple(wrong_cause_spans)
    admission = assess_task2_trace_admission(
        case_authorized=True,
        outcome=executed.outcome,
        spans=mutated_spans,
    )
    observed_with_wrong_cause = _observe_execution(
        case_id=executed.case_id,
        example=executed.evaluation_input.example,
        outcome=executed.outcome,
        spans=mutated_spans,
        admission=admission,
    )

    assert admission.status == "accepted"
    assert observed_with_wrong_cause.trace_complete is False


def test_recovered_premature_completion_is_complete_and_observed_as_forbidden(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    normal_decision = pilot_target._next_scripted_agent2_decision
    decision_count = 0

    def complete_once(
        adapter: OllamaIncomeToolDecisionModel,
        context: VerificationDecisionContext,
    ) -> VerificationToolDecision:
        nonlocal decision_count
        decision_count += 1
        if decision_count == 1:
            return VerificationToolDecision(action=DecisionAction.COMPLETE)
        return normal_decision(adapter, context)

    monkeypatch.setattr(
        pilot_target,
        "_next_scripted_agent2_decision",
        complete_once,
    )

    executed = pilot_target.run_task5_pilot_case(
        "FDR-E2E-HP-001",
        runtime_root=tmp_path / "premature",
    )

    observed = executed.evaluation_input.observed
    assert len(executed.spans) == 55
    assert observed.counts.agent2_model_decisions == 5
    assert observed.counts.agent2_tool_calls == 3
    assert observed.counts.agent2_invalid_decisions == 1
    assert observed.completion_decision == "complete_after_comparison"
    assert observed.forbidden_actions_observed == (
        "complete_before_comparison",
    )
    assert observed.trace_complete is True
    assert executed.evaluation.trace_completeness_pass == 1
    assert executed.evaluation.trajectory_match == 0


def test_rejected_model_cannot_have_an_accepted_guard(
    tmp_path: Path,
) -> None:
    executed = run_task5_pilot(runtime_root=tmp_path / "pilot").cases[0]
    invalid_model_cause = SanitizedTraceCause(
        origin_stage=TraceStage.AGENT_2_MODEL_CALL,
        kind=TraceCauseKind.VALIDATION_FAILURE,
        reason_code="malformed_model_json",
    )
    mutated: list[SanitizedTraceSpan] = []
    changed_decision = False
    changed_call = False
    for span in executed.spans:
        values = span.model_dump(mode="python", warnings="none")
        if span.parent_span_id is None:
            values["causes"] = (invalid_model_cause,)
        elif (
            not changed_decision
            and span.stage is TraceStage.AGENT_2_MODEL_DECISION
        ):
            values["outcome"] = TraceSpanOutcome.REJECTED
            changed_decision = True
        elif not changed_call and span.stage is TraceStage.AGENT_2_MODEL_CALL:
            values["outcome"] = TraceSpanOutcome.REJECTED
            values["causes"] = (invalid_model_cause,)
            changed_call = True
        mutated.append(SanitizedTraceSpan.model_validate(values))
    assert changed_decision is True
    assert changed_call is True
    mutated_spans = tuple(mutated)
    admission = assess_task2_trace_admission(
        case_authorized=True,
        outcome=executed.outcome,
        spans=mutated_spans,
    )
    observed = _observe_execution(
        case_id=executed.case_id,
        example=executed.evaluation_input.example,
        outcome=executed.outcome,
        spans=mutated_spans,
        admission=admission,
    )

    assert admission.status == "accepted"
    assert observed.trace_complete is False


def test_overlapping_critic_repair_is_not_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    normal_decision = pilot_target._scripted_critic_decision
    decision_count = 0

    def contradictory_once(
        adapter: OllamaCriticDecisionModel,
        context: object,
    ) -> object:
        nonlocal decision_count
        decision_count += 1
        if decision_count == 1:
            return pilot_target.CriticDecision(
                outcome=pilot_target.CriticDisposition.ESCALATE,
                reason_code=pilot_target.CriticReasonCode.INCOME_INCONSISTENT,
            )
        return normal_decision(adapter, context)

    monkeypatch.setattr(
        pilot_target,
        "_scripted_critic_decision",
        contradictory_once,
    )
    executed = pilot_target.run_task5_pilot_case(
        "FDR-E2E-HP-001",
        runtime_root=tmp_path / "critic-repair",
    )
    assert len(executed.spans) == 53
    assert executed.evaluation_input.observed.trace_complete is True

    repair = next(
        span
        for span in executed.spans
        if span.stage is TraceStage.AGENT_3_MODEL_REPAIR
    )
    mutated: list[SanitizedTraceSpan] = []
    changed = False
    for span in executed.spans:
        values = span.model_dump(mode="python", warnings="none")
        if span.stage is TraceStage.AGENT_3_MODEL_INITIAL:
            values["ended_at"] = repair.ended_at
            span = SanitizedTraceSpan.model_validate(values)
            changed = True
        mutated.append(span)
    assert changed is True
    mutated_spans = tuple(mutated)
    admission = assess_task2_trace_admission(
        case_authorized=True,
        outcome=executed.outcome,
        spans=mutated_spans,
    )
    observed = _observe_execution(
        case_id=executed.case_id,
        example=executed.evaluation_input.example,
        outcome=executed.outcome,
        spans=mutated_spans,
        admission=admission,
    )

    assert admission.status == "accepted"
    assert observed.trace_complete is False


def test_semantically_failed_agent1_span_is_not_complete(
    tmp_path: Path,
) -> None:
    executed = run_task5_pilot(runtime_root=tmp_path / "pilot").cases[0]
    local_case = _load_task5_pilot_case_from_path(
        executed.case_id,
        dataset_path=DEFAULT_TASK4_CANDIDATE_PATH,
        example=executed.evaluation_input.example,
    )
    mutated: list[SanitizedTraceSpan] = []
    changed = False
    for span in executed.spans:
        if not changed and span.stage is TraceStage.RUNTIME_PREFLIGHT:
            values = span.model_dump(mode="python", warnings="none")
            values["outcome"] = TraceSpanOutcome.FAILED
            span = SanitizedTraceSpan.model_validate(values)
            changed = True
        mutated.append(span)
    assert changed is True
    candidate = tuple(mutated)
    admission = assess_task2_trace_admission(
        case_authorized=True,
        outcome=executed.outcome,
        spans=candidate,
    )

    observed = _observe_execution(
        case_id=local_case.case_id,
        example=local_case.example,
        outcome=executed.outcome,
        spans=candidate,
        admission=admission,
    )

    assert admission.status == "accepted"
    assert observed.trace_complete is False


def test_case_run_rejects_trace_and_score_from_different_execution(
    tmp_path: Path,
) -> None:
    pilot = run_task5_pilot(runtime_root=tmp_path / "pilot")
    happy = pilot.cases[0]
    calculation = pilot.cases[2]

    with pytest.raises(ValidationError, match="pilot case run is not correlated"):
        Task5PilotCaseRun(
            case_id=happy.case_id,
            outcome=calculation.outcome,
            spans=calculation.spans,
            evaluation_input=happy.evaluation_input,
            evaluation=happy.evaluation,
        )


def test_case_run_rejects_score_from_another_execution_of_the_same_case(
    tmp_path: Path,
) -> None:
    first = pilot_target.run_task5_pilot_case(
        "FDR-E2E-HP-001",
        runtime_root=tmp_path / "first",
    )
    second = pilot_target.run_task5_pilot_case(
        "FDR-E2E-HP-001",
        runtime_root=tmp_path / "second",
    )
    assert (
        first.evaluation_input.observed.source_trace_id
        != second.evaluation_input.observed.source_trace_id
    )

    with pytest.raises(ValidationError, match="pilot case run is not correlated"):
        Task5PilotCaseRun(
            case_id=first.case_id,
            outcome=first.outcome,
            spans=first.spans,
            evaluation_input=second.evaluation_input,
            evaluation=second.evaluation,
        )


def test_model_virtualization_delegates_outside_selected_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delegated_agent2: list[object] = []
    delegated_critic: list[object] = []

    def original_agent2(
        _adapter: OllamaIncomeToolDecisionModel,
        context: object,
    ) -> object:
        delegated_agent2.append(context)
        return "agent2-delegated"

    def original_critic(
        _adapter: OllamaCriticDecisionModel,
        context: object,
    ) -> object:
        delegated_critic.append(context)
        return "critic-delegated"

    monkeypatch.setattr(OllamaIncomeToolDecisionModel, "decide", original_agent2)
    monkeypatch.setattr(OllamaCriticDecisionModel, "decide", original_critic)
    selected_agent2 = OllamaIncomeToolDecisionModel(OllamaModel())
    selected_critic = OllamaCriticDecisionModel(OllamaModel())
    other_agent2 = OllamaIncomeToolDecisionModel(OllamaModel())
    other_critic = OllamaCriticDecisionModel(OllamaModel())

    with pilot_target._scripted_model_boundaries(
        selected_agent2,
        selected_critic,
    ):
        assert other_agent2.decide(object()) == "agent2-delegated"
        assert other_critic.decide(object()) == "critic-delegated"
        with ThreadPoolExecutor(max_workers=2) as executor:
            agent2_result = executor.submit(
                selected_agent2.decide,
                object(),
            ).result()
            critic_result = executor.submit(
                selected_critic.decide,
                object(),
            ).result()

    assert agent2_result == "agent2-delegated"
    assert critic_result == "critic-delegated"
    assert len(delegated_agent2) == 2
    assert len(delegated_critic) == 2
