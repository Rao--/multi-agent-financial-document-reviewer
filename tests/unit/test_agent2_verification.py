from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from threading import Barrier, Lock, get_ident
from typing import Any

import pytest

from financial_reviewer.agents.agent2_verification import (
    AGENT2_GRAPH_RECURSION_LIMIT,
    DecisionAction,
    IncomeBasis,
    IncomeEvidence,
    IncomePeriod,
    IncomeVerificationAgent,
    IncomeVerificationRequest,
    IncomeVerificationResult,
    InvalidToolDecisionError,
    InvalidToolDecisionReason,
    MAX_VERIFICATION_MODEL_DECISIONS,
    MAX_VERIFICATION_TOOL_CALLS,
    ProviderToolDecisionModel,
    TransformationRule,
    VerificationDecisionContext,
    VerificationFailureCode,
    VerificationInputError,
    VerificationReason,
    VerificationStatus,
    VerificationToolDecision,
    VerificationToolName,
    VerificationWorkflowState,
)
from financial_reviewer.foundation.config import LocalModelSettings
from financial_reviewer.foundation.schemas import DocumentType, SourceProvenance
from financial_reviewer.local.model import (
    OllamaModel,
    _record_optional_local_model_usage,
)
from financial_reviewer.local.telemetry import (
    ReviewTraceExportError,
    ReviewTraceSession,
    SanitizedTraceSpan,
    TraceCauseKind,
    TraceSpanOutcome,
    TraceStage,
)


PAYSTUB_DOCUMENT_REF = "doc_" + ("1" * 32)
W2_DOCUMENT_REF = "doc_" + ("2" * 32)
SECOND_PAYSTUB_DOCUMENT_REF = "doc_" + ("3" * 32)
PAYSTUB_EVIDENCE_REF = "evidence_" + ("a" * 32)
W2_EVIDENCE_REF = "evidence_" + ("b" * 32)
SECOND_PAYSTUB_EVIDENCE_REF = "evidence_" + ("c" * 32)


def _provenance(document_ref: str, marker: str) -> SourceProvenance:
    """Create synthetic provenance without real document content or PII."""

    return SourceProvenance(
        document_id=document_ref,
        page_number=1,
        line_start=1,
        line_end=1,
        char_start=0,
        char_end=10,
        evidence_sha256=marker * 64,
        confidence=1.0,
    )


def _income_evidence(
    *,
    evidence_ref: str,
    document_ref: str,
    document_type: DocumentType,
    amount: str,
    period: IncomePeriod,
    basis: IncomeBasis = IncomeBasis.GROSS,
    calendar_year: int = 2025,
    marker: str,
) -> IncomeEvidence:
    """Build one validated synthetic Agent 2 input fact."""

    return IncomeEvidence(
        evidence_ref=evidence_ref,
        document_ref=document_ref,
        document_type=document_type,
        amount=Decimal(amount),
        period=period,
        income_basis=basis,
        calendar_year=calendar_year,
        provenance=(_provenance(document_ref, marker),),
    )


def _request(
    *,
    paystub_amount: str = "6000.00",
    w2_amount: str = "72000.00",
    paystub_basis: IncomeBasis = IncomeBasis.GROSS,
    w2_basis: IncomeBasis = IncomeBasis.GROSS,
    paystub_year: int = 2025,
    w2_year: int = 2025,
) -> IncomeVerificationRequest:
    """Create the supported synthetic paystub/W-2 verification request."""

    return IncomeVerificationRequest(
        evidence=(
            _income_evidence(
                evidence_ref=PAYSTUB_EVIDENCE_REF,
                document_ref=PAYSTUB_DOCUMENT_REF,
                document_type=DocumentType.PAY_STUB,
                amount=paystub_amount,
                period=IncomePeriod.MONTHLY,
                basis=paystub_basis,
                calendar_year=paystub_year,
                marker="a",
            ),
            _income_evidence(
                evidence_ref=W2_EVIDENCE_REF,
                document_ref=W2_DOCUMENT_REF,
                document_type=DocumentType.TAX_FORM,
                amount=w2_amount,
                period=IncomePeriod.ANNUAL,
                basis=w2_basis,
                calendar_year=w2_year,
                marker="b",
            ),
        )
    )


DecisionStep = (
    VerificationToolDecision
    | Exception
    | Callable[[VerificationDecisionContext], VerificationToolDecision]
    | Any
)


class _ScriptedDecisionModel:
    """Test double that records every safe context supplied by Agent 2."""

    def __init__(self, steps: list[DecisionStep]) -> None:
        self.steps = list(steps)
        self.contexts: list[VerificationDecisionContext] = []

    def decide(self, context: VerificationDecisionContext) -> VerificationToolDecision:
        self.contexts.append(context)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return step(context)
        return step


class _UsageScriptedDecisionModel(_ScriptedDecisionModel):
    """Exercise the request-scoped usage hook without a model response body."""

    def decide(self, context: VerificationDecisionContext) -> VerificationToolDecision:
        _record_optional_local_model_usage(
            {"prompt_eval_count": 17, "eval_count": 5}
        )
        return super().decide(context)


class _ConcurrentUsageDecisionModel:
    """Drive two shared-agent runs while assigning thread-distinct usage."""

    def __init__(self, first_call_barrier: Barrier) -> None:
        self._barrier = first_call_barrier
        self._lock = Lock()
        self._usage_by_thread: dict[int, tuple[int, int]] = {}

    def decide(self, context: VerificationDecisionContext) -> VerificationToolDecision:
        thread_id = get_ident()
        with self._lock:
            first_call = thread_id not in self._usage_by_thread
            if first_call:
                sequence = len(self._usage_by_thread) + 1
                self._usage_by_thread[thread_id] = (sequence * 101, sequence * 11)
            usage = self._usage_by_thread[thread_id]
        if first_call:
            self._barrier.wait(timeout=5)
        _record_optional_local_model_usage(
            {"prompt_eval_count": usage[0], "eval_count": usage[1]}
        )

        if not context.normalized_income:
            paystub = next(
                item
                for item in context.evidence
                if item.document_type is DocumentType.PAY_STUB
            )
            return VerificationToolDecision(
                action=DecisionAction.CALL_TOOL,
                tool_name=VerificationToolName.NORMALIZE_PAYSTUB_INCOME,
                evidence_ref=paystub.evidence_ref,
            )
        if len(context.normalized_income) == 1:
            w2 = next(
                item
                for item in context.evidence
                if item.document_type is DocumentType.TAX_FORM
            )
            return VerificationToolDecision(
                action=DecisionAction.CALL_TOOL,
                tool_name=VerificationToolName.NORMALIZE_W2_INCOME,
                evidence_ref=w2.evidence_ref,
            )
        if not any(item.comparison_result is not None for item in context.observations):
            refs = tuple(item.normalized_ref for item in context.normalized_income)
            return VerificationToolDecision(
                action=DecisionAction.CALL_TOOL,
                tool_name=VerificationToolName.COMPARE_INCOME_SOURCES,
                left_normalized_ref=refs[0],
                right_normalized_ref=refs[1],
            )
        return VerificationToolDecision(action=DecisionAction.COMPLETE)


class _CapturingTraceSink:
    """Retain only revalidated closed spans for hierarchy assertions."""

    def __init__(self) -> None:
        self.spans: list[SanitizedTraceSpan] = []

    def emit_span(self, span: SanitizedTraceSpan) -> None:
        self.spans.append(
            SanitizedTraceSpan.model_validate(
                span.model_dump(mode="python", warnings="none")
            )
        )


class _UnavailableTraceSink:
    """Represent an optional exporter outage with no application exception text."""

    def emit_span(self, _span: SanitizedTraceSpan) -> None:
        raise ReviewTraceExportError("trace_unavailable")


class _RawDecision:
    """Represent malformed model JSON that bypassed normal object construction."""

    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def model_dump(self, **_: object) -> dict[str, object]:
        return self.payload


def _normalize_paystub() -> VerificationToolDecision:
    return VerificationToolDecision(
        action=DecisionAction.CALL_TOOL,
        tool_name=VerificationToolName.NORMALIZE_PAYSTUB_INCOME,
        evidence_ref=PAYSTUB_EVIDENCE_REF,
    )


def _normalize_w2() -> VerificationToolDecision:
    return VerificationToolDecision(
        action=DecisionAction.CALL_TOOL,
        tool_name=VerificationToolName.NORMALIZE_W2_INCOME,
        evidence_ref=W2_EVIDENCE_REF,
    )


def _compare(context: VerificationDecisionContext) -> VerificationToolDecision:
    refs = tuple(item.normalized_ref for item in context.normalized_income)
    assert len(refs) == 2
    return VerificationToolDecision(
        action=DecisionAction.CALL_TOOL,
        tool_name=VerificationToolName.COMPARE_INCOME_SOURCES,
        left_normalized_ref=refs[0],
        right_normalized_ref=refs[1],
    )


def _complete() -> VerificationToolDecision:
    return VerificationToolDecision(action=DecisionAction.COMPLETE)


def _happy_steps() -> list[DecisionStep]:
    return [_normalize_paystub(), _normalize_w2(), _compare, _complete()]


_AGENT2_INTERNAL_TRACE_STAGES = {
    TraceStage.AGENT_2_REQUEST_VALIDATION,
    TraceStage.AGENT_2_MODEL_DECISION,
    TraceStage.AGENT_2_MODEL_CALL,
    TraceStage.AGENT_2_DECISION_GUARD,
    TraceStage.AGENT_2_EXECUTE_TOOL,
    TraceStage.AGENT_2_TOOL_CALL,
    TraceStage.AGENT_2_FINALIZE,
}


def _traced_verify(
    agent: IncomeVerificationAgent,
    request: IncomeVerificationRequest,
) -> tuple[
    IncomeVerificationResult,
    tuple[SanitizedTraceSpan, ...],
    ReviewTraceSession,
]:
    """Run Agent 2 beneath a private parent and close the local test tree."""

    sink = _CapturingTraceSink()
    session = ReviewTraceSession(sink)
    root = session.start_root()
    agent_parent = root.start_child(TraceStage.AGENT_2_VERIFICATION)
    result = agent.verify_with_trace_parent(
        request,
        trace_parent=agent_parent,
    )
    terminal = (
        TraceSpanOutcome.FAILED
        if result.status is VerificationStatus.FAILED
        else TraceSpanOutcome.SUCCEEDED
    )
    agent_parent.finish(terminal)
    root.finish(terminal)
    return result, tuple(sink.spans), session


def test_agent2_traced_boundary_rejects_wrong_or_completed_parent() -> None:
    """Only one active Agent 2 outer span can own internal graph spans."""

    session = ReviewTraceSession(_CapturingTraceSink())
    root = session.start_root()
    agent = IncomeVerificationAgent(_ScriptedDecisionModel(_happy_steps()))

    with pytest.raises(TypeError, match="verification trace parent"):
        agent.verify_with_trace_parent(_request(), trace_parent=root)

    agent_parent = root.start_child(TraceStage.AGENT_2_VERIFICATION)
    agent_parent.finish(TraceSpanOutcome.FAILED)
    with pytest.raises(RuntimeError, match="already complete"):
        agent.verify_with_trace_parent(_request(), trace_parent=agent_parent)

    root.finish(TraceSpanOutcome.FAILED)


def test_agent2_calls_three_explicit_tools_and_preserves_provenance() -> None:
    model = _ScriptedDecisionModel(_happy_steps())

    result = IncomeVerificationAgent(model).verify(_request())

    assert result.status is VerificationStatus.CONSISTENT
    assert result.evidence_complete is True
    assert result.tool_call_count == 3
    assert result.invalid_decision_count == 0
    assert len(result.normalized_income) == 2
    assert {item.monthly_amount for item in result.normalized_income} == {
        Decimal("6000.00")
    }
    assert {item.transformation_rule for item in result.normalized_income} == {
        TransformationRule.PAYSTUB_MONTHLY_V1,
        TransformationRule.W2_ANNUAL_TO_MONTHLY_V1,
    }
    assert all(item.provenance for item in result.normalized_income)
    assert result.comparisons[0].amount_difference == Decimal("0.00")
    assert result.comparisons[0].reason_code is VerificationReason.EXACT_MATCH

    serialized_contexts = "\n".join(context.model_dump_json() for context in model.contexts)
    assert '"amount"' not in serialized_contexts
    assert '"provenance"' not in serialized_contexts
    assert "6000.00" not in serialized_contexts
    assert "72000.00" not in serialized_contexts


def test_agent2_exposes_five_node_graph_and_keeps_state_callback_safe() -> None:
    """The agentic loop is a real graph without financial data in graph state."""

    agent = IncomeVerificationAgent(_ScriptedDecisionModel(_happy_steps()))

    result = agent.verify(_request())

    assert result.status is VerificationStatus.CONSISTENT
    assert set(agent.workflow_node_names) == {
        "validate_request",
        "model_decision",
        "decision_guard",
        "execute_tool",
        "finalize",
    }
    assert agent._artifacts == {}
    assert AGENT2_GRAPH_RECURSION_LIMIT == 20
    assert set(VerificationWorkflowState.__annotations__) == {
        "run_token",
        "request_validated",
        "model_decision_count",
        "tool_call_count",
        "invalid_decision_count",
        "decision_ready",
        "result_ready",
        "next_step",
        "failure_code",
    }
    forbidden_state_fields = {
        "amount",
        "provenance",
        "request",
        "normalized_income",
        "comparison",
        "prompt",
        "model_output",
        "observations",
        "decision",
    }
    assert forbidden_state_fields.isdisjoint(VerificationWorkflowState.__annotations__)
    mermaid = agent._graph.get_graph().draw_mermaid()
    assert "model_decision --> decision_guard" in mermaid
    assert "decision_guard -.-> model_decision" in mermaid
    assert "decision_guard -.-> execute_tool" in mermaid
    assert "execute_tool -.-> model_decision" in mermaid


def test_agent2_detects_exact_policy_mismatch_with_deterministic_delta() -> None:
    result = IncomeVerificationAgent(_ScriptedDecisionModel(_happy_steps())).verify(
        _request(w2_amount="69600.00")
    )

    assert result.status is VerificationStatus.INCONSISTENT
    comparison = result.comparisons[0]
    assert comparison.amount_difference == Decimal("200.00")
    assert comparison.percentage_difference == Decimal("3.33")
    assert comparison.reason_code is VerificationReason.INCOME_VALUES_INCONSISTENT


@pytest.mark.parametrize(
    ("verification_request", "reason"),
    [
        (
            _request(w2_basis=IncomeBasis.TAXABLE),
            VerificationReason.INCOME_BASIS_NOT_COMPARABLE,
        ),
        (
            _request(w2_year=2024),
            VerificationReason.INCOME_PERIOD_NOT_COMPARABLE,
        ),
    ],
)
def test_agent2_refuses_incompatible_sources(
    verification_request: IncomeVerificationRequest,
    reason: VerificationReason,
) -> None:
    result = IncomeVerificationAgent(_ScriptedDecisionModel(_happy_steps())).verify(
        verification_request
    )

    assert result.status is VerificationStatus.NOT_COMPARABLE
    assert result.comparisons[0].reason_code is reason
    assert result.comparisons[0].amount_difference is None
    assert result.comparisons[0].percentage_difference is None
    assert result.unsupported_reasons == (reason,)


def test_agent2_marks_unsupported_document_pair_without_tool_calls() -> None:
    request = IncomeVerificationRequest(
        evidence=(
            _request().evidence[0],
            _income_evidence(
                evidence_ref=SECOND_PAYSTUB_EVIDENCE_REF,
                document_ref=SECOND_PAYSTUB_DOCUMENT_REF,
                document_type=DocumentType.PAY_STUB,
                amount="6000.00",
                period=IncomePeriod.MONTHLY,
                marker="c",
            ),
        )
    )

    result = IncomeVerificationAgent(
        _ScriptedDecisionModel([_complete()])
    ).verify(request)

    assert result.status is VerificationStatus.INSUFFICIENT_EVIDENCE
    assert result.tool_call_count == 0
    assert result.unsupported_reasons == (
        VerificationReason.UNSUPPORTED_DOCUMENT_COMBINATION,
    )


def test_agent2_allows_one_rejected_tool_call_then_recovers() -> None:
    invalid_call = VerificationToolDecision(
        action=DecisionAction.CALL_TOOL,
        tool_name=VerificationToolName.NORMALIZE_W2_INCOME,
        evidence_ref=PAYSTUB_EVIDENCE_REF,
    )
    model = _ScriptedDecisionModel([invalid_call, *_happy_steps()])

    result = IncomeVerificationAgent(model).verify(_request())

    assert result.status is VerificationStatus.CONSISTENT
    assert result.tool_call_count == MAX_VERIFICATION_TOOL_CALLS
    assert result.invalid_decision_count == 1
    assert len(model.contexts) == MAX_VERIFICATION_MODEL_DECISIONS


def test_agent2_retries_one_malformed_model_decision_only() -> None:
    malformed = _RawDecision(
        {"action": "call_tool", "tool_name": "delete_document"}
    )
    result = IncomeVerificationAgent(
        _ScriptedDecisionModel([malformed, *_happy_steps()])
    ).verify(_request())

    assert result.status is VerificationStatus.CONSISTENT
    assert result.invalid_decision_count == 1
    assert result.tool_call_count == 3


def test_agent2_fails_closed_after_second_invalid_decision() -> None:
    malformed = _RawDecision(
        {"action": "call_tool", "tool_name": "delete_document"}
    )
    result = IncomeVerificationAgent(
        _ScriptedDecisionModel([malformed, malformed])
    ).verify(_request())

    assert result.status is VerificationStatus.FAILED
    assert result.failure_code is VerificationFailureCode.INVALID_MODEL_DECISION
    assert result.evidence_complete is False
    assert result.normalized_income == ()
    assert result.comparisons == ()


def test_agent2_enforces_tool_call_ceiling() -> None:
    repeated_calls = [_normalize_paystub()] * MAX_VERIFICATION_MODEL_DECISIONS
    model = _ScriptedDecisionModel(repeated_calls)

    result = IncomeVerificationAgent(model).verify(_request())

    assert result.status is VerificationStatus.FAILED
    assert result.failure_code is VerificationFailureCode.TOOL_CALL_LIMIT_REACHED
    assert result.tool_call_count == MAX_VERIFICATION_TOOL_CALLS
    assert len(model.contexts) == MAX_VERIFICATION_TOOL_CALLS


def test_agent2_rejected_fourth_tool_cannot_trigger_a_fifth_decision() -> None:
    invalid_fourth_call = VerificationToolDecision(
        action=DecisionAction.CALL_TOOL,
        tool_name=VerificationToolName.NORMALIZE_W2_INCOME,
        evidence_ref=PAYSTUB_EVIDENCE_REF,
    )
    model = _ScriptedDecisionModel(
        [
            _normalize_paystub(),
            _normalize_w2(),
            _normalize_paystub(),
            invalid_fourth_call,
            _complete(),
        ]
    )

    result = IncomeVerificationAgent(model).verify(_request())

    assert result.status is VerificationStatus.FAILED
    assert result.failure_code is VerificationFailureCode.TOOL_CALL_LIMIT_REACHED
    assert result.tool_call_count == MAX_VERIFICATION_TOOL_CALLS
    assert result.invalid_decision_count == 1
    assert len(model.contexts) == MAX_VERIFICATION_TOOL_CALLS


def test_agent2_redundant_fourth_tool_after_comparison_cannot_release() -> None:
    model = _ScriptedDecisionModel(
        [
            _normalize_paystub(),
            _normalize_w2(),
            _compare,
            _normalize_paystub(),
            _complete(),
        ]
    )

    result = IncomeVerificationAgent(model).verify(_request())

    assert result.status is VerificationStatus.FAILED
    assert result.failure_code is VerificationFailureCode.TOOL_CALL_LIMIT_REACHED
    assert result.tool_call_count == MAX_VERIFICATION_TOOL_CALLS
    assert len(model.contexts) == MAX_VERIFICATION_TOOL_CALLS


def test_agent2_sanitizes_model_failure_and_releases_no_partial_values() -> None:
    private_sentinel = "PRIVATE-MODEL-FAILURE-SENTINEL"
    result = IncomeVerificationAgent(
        _ScriptedDecisionModel([RuntimeError(private_sentinel)])
    ).verify(_request())

    assert result.status is VerificationStatus.FAILED
    assert result.failure_code is VerificationFailureCode.MODEL_DECISION_FAILED
    assert private_sentinel not in repr(result)
    assert result.normalized_income == ()


def test_invalid_constructed_request_never_reaches_decision_model() -> None:
    model = _ScriptedDecisionModel([_complete()])
    invalid = IncomeVerificationRequest.model_construct(
        evidence=(_request().evidence[0],)
    )

    with pytest.raises(VerificationInputError):
        IncomeVerificationAgent(model).verify(invalid)

    assert model.contexts == []


def _decision_from_safe_prompt(prompt: str) -> str:
    """Return the next synthetic model decision from amount-free prompt state."""

    marker = "Safe decision context JSON: "
    context = json.loads(prompt.split(marker, maxsplit=1)[1])
    normalized = context["normalized_income"]
    observations = context["observations"]
    normalized_sources = {item["source_evidence_ref"] for item in normalized}

    if len(normalized) < 2:
        evidence = next(
            item
            for item in context["evidence"]
            if item["evidence_ref"] not in normalized_sources
        )
        tool_name = (
            "normalize_paystub_income"
            if evidence["document_type"] == "pay_stub"
            else "normalize_w2_income"
        )
        return json.dumps(
            {
                "decision": {
                    "action": tool_name,
                    "evidence_ref": evidence["evidence_ref"],
                }
            }
        )

    comparison_seen = any(
        item.get("comparison_result") is not None for item in observations
    )
    if not comparison_seen:
        return json.dumps(
            {
                "decision": {
                    "action": "compare_income_sources",
                    "left_normalized_ref": normalized[0]["normalized_ref"],
                    "right_normalized_ref": normalized[1]["normalized_ref"],
                }
            }
        )
    return json.dumps({"decision": {"action": "complete"}})


def test_agent2_ollama_adapter_drives_full_tool_loop_without_financial_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_prompts: list[str] = []

    def generate_structured(
        _model: OllamaModel,
        task_name: str,
        prompt: str,
        response_schema: dict[str, Any],
    ) -> str:
        assert task_name == "agent2_income_verification"
        assert response_schema["additionalProperties"] is False
        captured_prompts.append(prompt)
        return _decision_from_safe_prompt(prompt)

    monkeypatch.setattr(OllamaModel, "generate_structured", generate_structured)
    adapter = ProviderToolDecisionModel(OllamaModel(LocalModelSettings()))

    result = IncomeVerificationAgent(adapter).verify(_request())

    assert result.status is VerificationStatus.CONSISTENT
    assert result.tool_call_count == 3
    assert len(captured_prompts) == 4
    joined = "\n".join(captured_prompts)
    assert "DO:" in joined
    assert "DO NOT:" in joined
    assert "include no other fields" in joined
    assert '"amount"' not in joined
    assert '"provenance"' not in joined
    assert "6000.00" not in joined
    assert "72000.00" not in joined


def test_agent2_retries_one_invalid_ollama_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def generate_structured(
        _model: OllamaModel,
        task_name: str,
        prompt: str,
        response_schema: dict[str, Any],
    ) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return '{"decision":{"action":"delete_document"}}'
        return _decision_from_safe_prompt(prompt)

    monkeypatch.setattr(OllamaModel, "generate_structured", generate_structured)
    adapter = ProviderToolDecisionModel(OllamaModel(LocalModelSettings()))

    result = IncomeVerificationAgent(adapter).verify(_request())

    assert result.status is VerificationStatus.CONSISTENT
    assert result.invalid_decision_count == 1
    assert result.tool_call_count == 3
    assert calls == MAX_VERIFICATION_MODEL_DECISIONS


def test_ollama_adapter_rejects_duplicate_decision_keys_without_echoing_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = "PRIVATE-DUPLICATE-OUTPUT-SENTINEL"

    def generate_structured(
        _model: OllamaModel,
        task_name: str,
        prompt: str,
        response_schema: dict[str, Any],
    ) -> str:
        return (
            '{"decision":{"action":"complete","action":"complete","unexpected":"'
            + sentinel
            + '"}}'
        )

    monkeypatch.setattr(OllamaModel, "generate_structured", generate_structured)
    adapter = ProviderToolDecisionModel(OllamaModel(LocalModelSettings()))
    context = IncomeVerificationAgent._decision_context(_request(), {}, [], 0)

    with pytest.raises(InvalidToolDecisionError) as captured:
        adapter.decide(context)

    assert sentinel not in str(captured.value)
    assert captured.value.reason is InvalidToolDecisionReason.DUPLICATE_JSON_KEY
    assert captured.value.invalid_fields == ()


def test_ollama_adapter_rejects_malformed_json_without_echoing_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = "PRIVATE-MALFORMED-OUTPUT-SENTINEL"

    def generate_structured(
        _model: OllamaModel,
        task_name: str,
        prompt: str,
        response_schema: dict[str, Any],
    ) -> str:
        # Truncated object: json.loads must raise JSONDecodeError on this text.
        return '{"decision":{"action":"complete","note":"' + sentinel

    monkeypatch.setattr(OllamaModel, "generate_structured", generate_structured)
    adapter = ProviderToolDecisionModel(OllamaModel(LocalModelSettings()))
    context = IncomeVerificationAgent._decision_context(_request(), {}, [], 0)

    with pytest.raises(InvalidToolDecisionError) as captured:
        adapter.decide(context)

    assert sentinel not in str(captured.value)
    assert captured.value.reason is InvalidToolDecisionReason.MALFORMED_JSON
    assert captured.value.invalid_fields == ()


def test_agent2_ollama_adapter_rejects_unapproved_transport() -> None:
    class UnapprovedTransport:
        def generate_structured(
            self,
            task_name: str,
            prompt: str,
            response_schema: dict[str, Any],
        ) -> str:
            return "{}"

    with pytest.raises(TypeError):
        ProviderToolDecisionModel(UnapprovedTransport())  # type: ignore[arg-type]


def test_ollama_adapter_reports_only_safe_argument_shape_on_schema_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def generate_structured(
        _model: OllamaModel,
        task_name: str,
        prompt: str,
        response_schema: dict[str, Any],
    ) -> str:
        return json.dumps(
            {
                "decision": {
                    "action": "complete",
                    "left_normalized_ref": "norm_" + ("1" * 32),
                    "right_normalized_ref": "norm_" + ("2" * 32),
                }
            }
        )

    monkeypatch.setattr(OllamaModel, "generate_structured", generate_structured)
    adapter = ProviderToolDecisionModel(OllamaModel(LocalModelSettings()))
    context = IncomeVerificationAgent._decision_context(_request(), {}, [], 0)

    with pytest.raises(InvalidToolDecisionError) as captured:
        adapter.decide(context)

    assert captured.value.reason is InvalidToolDecisionReason.SCHEMA_VIOLATION
    assert captured.value.proposed_action == "complete"
    assert captured.value.proposed_tool_name is None
    assert captured.value.non_null_argument_fields == (
        "left_normalized_ref",
        "right_normalized_ref",
    )


def test_agent2_traced_happy_path_has_exact_nested_node_and_call_tree() -> None:
    traced_agent = IncomeVerificationAgent(
        _ScriptedDecisionModel(_happy_steps())
    )
    traced, spans, _session = _traced_verify(traced_agent, _request())
    untraced = IncomeVerificationAgent(
        _ScriptedDecisionModel(_happy_steps())
    ).verify(_request())

    assert traced == untraced
    assert len({span.trace_id for span in spans}) == 1
    internal = [
        span for span in spans if span.stage in _AGENT2_INTERNAL_TRACE_STAGES
    ]
    assert len(internal) == 20
    assert [span.stage for span in internal] == [
        TraceStage.AGENT_2_REQUEST_VALIDATION,
        TraceStage.AGENT_2_MODEL_CALL,
        TraceStage.AGENT_2_MODEL_DECISION,
        TraceStage.AGENT_2_DECISION_GUARD,
        TraceStage.AGENT_2_TOOL_CALL,
        TraceStage.AGENT_2_EXECUTE_TOOL,
        TraceStage.AGENT_2_MODEL_CALL,
        TraceStage.AGENT_2_MODEL_DECISION,
        TraceStage.AGENT_2_DECISION_GUARD,
        TraceStage.AGENT_2_TOOL_CALL,
        TraceStage.AGENT_2_EXECUTE_TOOL,
        TraceStage.AGENT_2_MODEL_CALL,
        TraceStage.AGENT_2_MODEL_DECISION,
        TraceStage.AGENT_2_DECISION_GUARD,
        TraceStage.AGENT_2_TOOL_CALL,
        TraceStage.AGENT_2_EXECUTE_TOOL,
        TraceStage.AGENT_2_MODEL_CALL,
        TraceStage.AGENT_2_MODEL_DECISION,
        TraceStage.AGENT_2_DECISION_GUARD,
        TraceStage.AGENT_2_FINALIZE,
    ]
    assert Counter(span.stage for span in internal) == Counter(
        {
            TraceStage.AGENT_2_REQUEST_VALIDATION: 1,
            TraceStage.AGENT_2_MODEL_DECISION: 4,
            TraceStage.AGENT_2_MODEL_CALL: 4,
            TraceStage.AGENT_2_DECISION_GUARD: 4,
            TraceStage.AGENT_2_EXECUTE_TOOL: 3,
            TraceStage.AGENT_2_TOOL_CALL: 3,
            TraceStage.AGENT_2_FINALIZE: 1,
        }
    )

    by_id = {span.span_id: span for span in spans}
    outer = next(
        span for span in spans if span.stage is TraceStage.AGENT_2_VERIFICATION
    )
    direct_children = [
        span for span in internal if span.parent_span_id == outer.span_id
    ]
    assert Counter(span.stage for span in direct_children) == Counter(
        {
            TraceStage.AGENT_2_REQUEST_VALIDATION: 1,
            TraceStage.AGENT_2_MODEL_DECISION: 4,
            TraceStage.AGENT_2_DECISION_GUARD: 4,
            TraceStage.AGENT_2_EXECUTE_TOOL: 3,
            TraceStage.AGENT_2_FINALIZE: 1,
        }
    )
    assert all(
        by_id[span.parent_span_id].stage is TraceStage.AGENT_2_MODEL_DECISION
        for span in internal
        if span.stage is TraceStage.AGENT_2_MODEL_CALL
    )
    assert all(
        by_id[span.parent_span_id].stage is TraceStage.AGENT_2_EXECUTE_TOOL
        for span in internal
        if span.stage is TraceStage.AGENT_2_TOOL_CALL
    )

    model_calls = [
        span for span in internal if span.stage is TraceStage.AGENT_2_MODEL_CALL
    ]
    assert [span.details.attempt_number for span in model_calls] == [1, 2, 3, 4]
    assert [span.details.decision_action for span in model_calls] == [
        "call_tool",
        "call_tool",
        "call_tool",
        "complete",
    ]
    assert [span.details.tool_name for span in model_calls] == [
        "normalize_paystub_income",
        "normalize_w2_income",
        "compare_income_sources",
        None,
    ]
    assert all(span.details.retry_number is None for span in model_calls)
    tool_calls = [
        span for span in internal if span.stage is TraceStage.AGENT_2_TOOL_CALL
    ]
    assert [span.details.tool_call_number for span in tool_calls] == [1, 2, 3]
    assert [span.details.tool_name for span in tool_calls] == [
        "normalize_paystub_income",
        "normalize_w2_income",
        "compare_income_sources",
    ]
    assert all(span.outcome is TraceSpanOutcome.SUCCEEDED for span in model_calls)
    assert internal[0].outcome is TraceSpanOutcome.ACCEPTED
    assert internal[-1].outcome is TraceSpanOutcome.SUCCEEDED

    rendered = "".join(span.model_dump_json() for span in spans)
    for forbidden in ("6000.00", "72000.00", "provenance", "evidence_ref"):
        assert forbidden not in rendered


def test_agent2_traced_premature_completion_preserves_failure_and_retry() -> None:
    steps = [_normalize_paystub(), _complete(), _complete()]
    traced, spans, _session = _traced_verify(
        IncomeVerificationAgent(_ScriptedDecisionModel(list(steps))),
        _request(),
    )
    untraced = IncomeVerificationAgent(
        _ScriptedDecisionModel(list(steps))
    ).verify(_request())

    assert traced == untraced
    assert traced.status is VerificationStatus.FAILED
    assert traced.failure_code is VerificationFailureCode.INVALID_MODEL_DECISION
    assert traced.tool_call_count == 1
    assert traced.invalid_decision_count == 2
    internal = [
        span for span in spans if span.stage in _AGENT2_INTERNAL_TRACE_STAGES
    ]
    assert len(internal) == 13

    guards = [
        span
        for span in internal
        if span.stage is TraceStage.AGENT_2_DECISION_GUARD
    ]
    assert [span.outcome for span in guards] == [
        TraceSpanOutcome.ACCEPTED,
        TraceSpanOutcome.REJECTED,
        TraceSpanOutcome.FAILED,
    ]
    assert [cause.reason_code for cause in guards[1].causes] == [
        "premature_completion"
    ]
    assert [cause.kind for cause in guards[1].causes] == [
        TraceCauseKind.POLICY_BLOCK
    ]
    assert [cause.reason_code for cause in guards[2].causes] == [
        "premature_completion",
        "invalid_model_decision",
    ]

    retry_spans = [
        span
        for span in internal
        if span.details is not None and span.details.retry_number == 1
    ]
    assert [span.stage for span in retry_spans] == [
        TraceStage.AGENT_2_MODEL_CALL,
        TraceStage.AGENT_2_MODEL_DECISION,
        TraceStage.AGENT_2_DECISION_GUARD,
    ]
    assert all(span.details.attempt_number == 3 for span in retry_spans)
    finalize = next(
        span for span in internal if span.stage is TraceStage.AGENT_2_FINALIZE
    )
    assert finalize.outcome is TraceSpanOutcome.FAILED
    assert finalize.causes == ()


def test_agent2_model_call_captures_only_paired_usage_counts() -> None:
    result, spans, _session = _traced_verify(
        IncomeVerificationAgent(_UsageScriptedDecisionModel(_happy_steps())),
        _request(),
    )

    assert result.status is VerificationStatus.CONSISTENT
    model_calls = [
        span for span in spans if span.stage is TraceStage.AGENT_2_MODEL_CALL
    ]
    assert len(model_calls) == 4
    assert all(span.details.input_token_count == 17 for span in model_calls)
    assert all(span.details.output_token_count == 5 for span in model_calls)


def test_shared_agent_concurrent_traces_keep_usage_and_hierarchy_isolated() -> None:
    """Per-request artifacts and ContextVar counters cannot cross run boundaries."""

    agent = IncomeVerificationAgent(_ConcurrentUsageDecisionModel(Barrier(2)))
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(_traced_verify, agent, _request())
            for _ in range(2)
        ]
        runs = [future.result(timeout=10) for future in futures]

    assert all(result.status is VerificationStatus.CONSISTENT for result, _, _ in runs)
    assert len({spans[0].trace_id for _, spans, _ in runs}) == 2
    observed_usage: set[tuple[int, int]] = set()
    for _result, spans, _session in runs:
        model_calls = [
            span for span in spans if span.stage is TraceStage.AGENT_2_MODEL_CALL
        ]
        assert len(model_calls) == 4
        run_usage = {
            (
                span.details.input_token_count,
                span.details.output_token_count,
            )
            for span in model_calls
            if span.details is not None
        }
        assert len(run_usage) == 1
        observed_usage.update(run_usage)
    assert observed_usage == {(101, 11), (202, 22)}


def test_agent2_rejected_tool_trace_owns_cause_and_marks_single_retry() -> None:
    invalid_call = VerificationToolDecision(
        action=DecisionAction.CALL_TOOL,
        tool_name=VerificationToolName.NORMALIZE_W2_INCOME,
        evidence_ref=PAYSTUB_EVIDENCE_REF,
    )
    steps = [invalid_call, *_happy_steps()]
    traced, spans, _session = _traced_verify(
        IncomeVerificationAgent(_ScriptedDecisionModel(list(steps))),
        _request(),
    )
    untraced = IncomeVerificationAgent(
        _ScriptedDecisionModel(list(steps))
    ).verify(_request())

    assert traced == untraced
    assert traced.status is VerificationStatus.CONSISTENT
    assert traced.invalid_decision_count == 1
    assert traced.tool_call_count == 4
    tool_calls = [
        span for span in spans if span.stage is TraceStage.AGENT_2_TOOL_CALL
    ]
    execute_nodes = [
        span for span in spans if span.stage is TraceStage.AGENT_2_EXECUTE_TOOL
    ]
    assert [span.outcome for span in tool_calls] == [
        TraceSpanOutcome.REJECTED,
        TraceSpanOutcome.SUCCEEDED,
        TraceSpanOutcome.SUCCEEDED,
        TraceSpanOutcome.SUCCEEDED,
    ]
    assert tool_calls[0].causes[0].reason_code == "invalid_tool_arguments"
    assert tool_calls[0].causes[0].kind is TraceCauseKind.VALIDATION_FAILURE
    assert execute_nodes[0].outcome is TraceSpanOutcome.REJECTED
    assert execute_nodes[0].causes == ()
    retry_spans = [
        span
        for span in spans
        if span.details is not None and span.details.retry_number == 1
    ]
    assert [span.stage for span in retry_spans] == [
        TraceStage.AGENT_2_MODEL_CALL,
        TraceStage.AGENT_2_MODEL_DECISION,
        TraceStage.AGENT_2_DECISION_GUARD,
    ]
    assert all(span.details.attempt_number == 2 for span in retry_spans)


def test_agent2_tool_ceiling_stops_after_fourth_tool_without_fifth_model_call() -> None:
    steps = [_normalize_paystub()] * MAX_VERIFICATION_MODEL_DECISIONS
    traced, spans, _session = _traced_verify(
        IncomeVerificationAgent(_ScriptedDecisionModel(list(steps))),
        _request(),
    )
    untraced = IncomeVerificationAgent(
        _ScriptedDecisionModel(list(steps))
    ).verify(_request())

    assert traced == untraced
    assert traced.status is VerificationStatus.FAILED
    assert traced.failure_code is VerificationFailureCode.TOOL_CALL_LIMIT_REACHED
    assert traced.tool_call_count == MAX_VERIFICATION_TOOL_CALLS
    guards = [
        span
        for span in spans
        if span.stage is TraceStage.AGENT_2_DECISION_GUARD
    ]
    tool_calls = [
        span for span in spans if span.stage is TraceStage.AGENT_2_TOOL_CALL
    ]
    execute_nodes = [
        span for span in spans if span.stage is TraceStage.AGENT_2_EXECUTE_TOOL
    ]
    assert len(guards) == MAX_VERIFICATION_TOOL_CALLS
    assert len(tool_calls) == MAX_VERIFICATION_TOOL_CALLS
    assert len(execute_nodes) == MAX_VERIFICATION_TOOL_CALLS
    assert all(span.outcome is TraceSpanOutcome.SUCCEEDED for span in tool_calls)
    assert all(span.outcome is TraceSpanOutcome.ACCEPTED for span in guards)
    assert [span.outcome for span in execute_nodes] == [
        TraceSpanOutcome.SUCCEEDED,
        TraceSpanOutcome.SUCCEEDED,
        TraceSpanOutcome.SUCCEEDED,
        TraceSpanOutcome.BLOCKED,
    ]
    assert [cause.reason_code for cause in execute_nodes[-1].causes] == [
        "tool_call_limit_reached"
    ]


def test_agent2_trace_reason_fallback_cannot_change_invalid_result() -> None:
    malformed_reason_1 = InvalidToolDecisionError(  # type: ignore[arg-type]
        "not-an-allowlisted-reason"
    )
    malformed_reason_2 = InvalidToolDecisionError(  # type: ignore[arg-type]
        "not-an-allowlisted-reason"
    )
    traced, spans, _session = _traced_verify(
        IncomeVerificationAgent(
            _ScriptedDecisionModel([malformed_reason_1, malformed_reason_2])
        ),
        _request(),
    )
    untraced = IncomeVerificationAgent(
        _ScriptedDecisionModel(
            [
                InvalidToolDecisionError(  # type: ignore[arg-type]
                    "not-an-allowlisted-reason"
                ),
                InvalidToolDecisionError(  # type: ignore[arg-type]
                    "not-an-allowlisted-reason"
                ),
            ]
        )
    ).verify(_request())

    assert traced == untraced
    assert traced.failure_code is VerificationFailureCode.INVALID_MODEL_DECISION
    rejected_calls = [
        span for span in spans if span.stage is TraceStage.AGENT_2_MODEL_CALL
    ]
    assert [span.outcome for span in rejected_calls] == [
        TraceSpanOutcome.REJECTED,
        TraceSpanOutcome.REJECTED,
    ]
    assert all(
        span.causes[0].reason_code == "invalid_model_decision"
        for span in rejected_calls
    )


def test_agent2_operational_model_failure_has_nested_safe_cause() -> None:
    traced, spans, _session = _traced_verify(
        IncomeVerificationAgent(
            _ScriptedDecisionModel([RuntimeError("PRIVATE MODEL SENTINEL")])
        ),
        _request(),
    )
    untraced = IncomeVerificationAgent(
        _ScriptedDecisionModel([RuntimeError("PRIVATE MODEL SENTINEL")])
    ).verify(_request())

    assert traced == untraced
    model_call = next(
        span for span in spans if span.stage is TraceStage.AGENT_2_MODEL_CALL
    )
    model_node = next(
        span for span in spans if span.stage is TraceStage.AGENT_2_MODEL_DECISION
    )
    guard = next(
        span for span in spans if span.stage is TraceStage.AGENT_2_DECISION_GUARD
    )
    finalize = next(
        span for span in spans if span.stage is TraceStage.AGENT_2_FINALIZE
    )
    assert model_call.outcome is TraceSpanOutcome.FAILED
    assert model_call.causes[0].reason_code == "model_decision_failed"
    assert model_node.outcome is TraceSpanOutcome.FAILED
    assert model_node.causes == ()
    assert guard.outcome is TraceSpanOutcome.BLOCKED
    assert guard.causes == ()
    assert finalize.outcome is TraceSpanOutcome.FAILED
    assert finalize.causes == ()
    assert "PRIVATE MODEL SENTINEL" not in "".join(
        span.model_dump_json() for span in spans
    )


def test_agent2_trace_export_failure_does_not_change_happy_result() -> None:
    expected = IncomeVerificationAgent(
        _ScriptedDecisionModel(_happy_steps())
    ).verify(_request())
    agent = IncomeVerificationAgent(_ScriptedDecisionModel(_happy_steps()))
    session = ReviewTraceSession(_UnavailableTraceSink())
    root = session.start_root()
    agent_parent = root.start_child(TraceStage.AGENT_2_VERIFICATION)

    actual = agent.verify_with_trace_parent(
        _request(),
        trace_parent=agent_parent,
    )
    agent_parent.finish(TraceSpanOutcome.SUCCEEDED)
    root.finish(TraceSpanOutcome.SUCCEEDED)

    assert actual == expected
    assert session.export_failure_count == 22
    assert agent._artifacts == {}


@pytest.mark.parametrize("normalized_count", [0, 1, 2])
@pytest.mark.parametrize("comparison_state", ["none", "rejected", "succeeded"])
def test_prompt_progress_tracks_sources_and_only_successful_comparisons(
    normalized_count: int, comparison_state: str,
) -> None:
    from financial_reviewer.agents.agent2_verification import (
        NormalizedIncomeDescriptor, ToolObservationCode, ToolObservationStatus,
        VerificationToolObservation,
    )

    context = IncomeVerificationAgent._decision_context(_request(), {}, [], 0)
    normalized = tuple(
        NormalizedIncomeDescriptor(
            normalized_ref="norm_" + str(index + 1) * 32,
            source_evidence_ref=item.evidence_ref,
            document_type=item.document_type,
        )
        for index, item in enumerate(context.evidence[:normalized_count])
    )
    observations = [VerificationToolObservation(
        status=ToolObservationStatus.SUCCEEDED,
        code=ToolObservationCode.TOOL_COMPLETED,
        tool_name=VerificationToolName.NORMALIZE_PAYSTUB_INCOME,
    )]
    if comparison_state != "none":
        observations.append(VerificationToolObservation(
            status=ToolObservationStatus(comparison_state),
            code=(ToolObservationCode.TOOL_COMPLETED if comparison_state == "succeeded"
                  else ToolObservationCode.INVALID_TOOL_ARGUMENTS),
            tool_name=VerificationToolName.COMPARE_INCOME_SOURCES,
        ))
    context = context.model_copy(update={
        "normalized_income": normalized, "observations": tuple(observations),
    })
    prompt = ProviderToolDecisionModel._build_prompt(context)
    pending_json = prompt.split("Sources still requiring normalization: ", 1)[1].split("\n", 1)[0]
    pending = json.loads(pending_json)
    assert [item["evidence_ref"] for item in pending] == [
        item.evidence_ref for item in context.evidence[normalized_count:]
    ]
    expected = "true" if comparison_state == "succeeded" else "false"
    assert "Successful income comparison exists: " + expected in prompt
    assert json.loads(prompt.split("Safe decision context JSON: ", 1)[1]) == context.model_dump(mode="json")
    assert all(secret not in prompt for secret in ("6000.00", "72000.00", '"amount"', '"provenance"'))
