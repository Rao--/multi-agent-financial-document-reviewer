"""Offline tests for two golden-harness fixes.

1. The observed verification reason is derived from the verification status the
   workflow returned, and that mapping is checked against the comparison code.
2. Failed attempts carry only an exception class name, never a message.
"""

from decimal import Decimal
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from financial_reviewer.agents import agent2_verification as agent2
from financial_reviewer.evals import golden_target as target


def _outcome(status: str | None):
    if status is None:
        return SimpleNamespace(verification_status=None)
    return SimpleNamespace(verification_status=SimpleNamespace(value=status))


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("consistent", "exact_match"),
        ("inconsistent", "income_values_inconsistent"),
        ("not_comparable", None),
        (None, None),
    ],
)
def test_observed_reason_follows_the_verification_status(status, expected) -> None:
    assert target._observed_verification_reason(_outcome(status)) == expected


def _compare(left_amount: str, right_amount: str):
    basis = object()  # the comparison checks basis by identity; one shared object matches
    normalized = {
        ref: SimpleNamespace(
            income_basis=basis,
            calendar_year=2025,
            monthly_amount=Decimal(amount),
            normalized_ref=ref,
        )
        for ref, amount in (("left", left_amount), ("right", right_amount))
    }
    return agent2._compare_income_sources("left", "right", normalized)


def test_comparison_gives_exact_match_only_when_consistent() -> None:
    comparison = _compare("1000.00", "1000.00")
    assert comparison.result is agent2.ComparisonResult.CONSISTENT
    assert comparison.reason_code is agent2.VerificationReason.EXACT_MATCH


def test_comparison_gives_values_inconsistent_only_when_inconsistent() -> None:
    comparison = _compare("1000.00", "1200.00")
    assert comparison.result is agent2.ComparisonResult.INCONSISTENT
    assert comparison.reason_code is agent2.VerificationReason.INCOME_VALUES_INCONSISTENT


def test_attempt_detail_is_only_valid_on_failed_attempts() -> None:
    with pytest.raises(ValidationError):
        target.Task6GoldenCaseAttempt(
            case_id="FDR-E2E-HP-008",
            status="evaluated",
            failure_detail="ValueError",
        )


@pytest.mark.parametrize("detail", ["ValueError: secret text", "bad name!", ""])
def test_attempt_detail_rejects_messages_and_free_text(detail) -> None:
    with pytest.raises(ValidationError):
        target.Task6GoldenCaseAttempt(
            case_id="FDR-E2E-HP-008",
            status="failed",
            failure_code="observation_invalid",
            failure_detail=detail,
        )


def test_attempt_detail_accepts_a_class_name() -> None:
    attempt = target.Task6GoldenCaseAttempt(
        case_id="FDR-E2E-HP-008",
        status="failed",
        failure_code="observation_invalid",
        failure_detail="ValidationError",
    )
    assert attempt.failure_detail == "ValidationError"


def test_target_error_carries_only_the_detail_it_was_given() -> None:
    error = target.Task6GoldenTargetError("observation_invalid", detail="KeyError")
    assert error.code == "observation_invalid"
    assert error.detail == "KeyError"
    assert str(error) == "observation_invalid"


def test_observation_failure_detail_names_first_failing_validation_field() -> None:
    from pydantic import BaseModel

    class _ObservedShape(BaseModel):
        agent2_tool_calls: int

    with pytest.raises(ValidationError) as captured:
        _ObservedShape(agent2_tool_calls="not-an-int")

    assert (
        target._observation_failure_detail(captured.value)
        == "ValidationError_agent2_tool_calls"
    )


def test_observation_failure_detail_keeps_non_validation_class_names() -> None:
    assert target._observation_failure_detail(KeyError("x")) == "KeyError"
