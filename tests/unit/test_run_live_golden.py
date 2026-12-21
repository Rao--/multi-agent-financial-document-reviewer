"""Offline tests for the live golden runner: transport guards and case comparison."""

import pytest

from financial_reviewer.evals import run_live_golden as runner


def _summary(transport: str, cases: list[tuple[str, str, bool]]) -> dict:
    return {
        "schema": runner.SUMMARY_SCHEMA,
        "transport": transport,
        "cases": [
            {"case_id": case_id, "attempt_status": "evaluated", "status": status, "release_allowed": release}
            for case_id, status, release in cases
        ],
    }


def test_transport_is_required() -> None:
    with pytest.raises(SystemExit):
        runner.main(["--output", "out.json"])


def test_unknown_transport_is_rejected() -> None:
    with pytest.raises(SystemExit):
        runner.main(["--transport", "cloud", "--output", "out.json"])


def test_bedrock_selection_requires_the_approved_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINANCIAL_REVIEWER_MODEL_PROVIDER", "bedrock")
    monkeypatch.setenv("FINANCIAL_REVIEWER_BEDROCK_MODEL_ID", "us.anthropic.claude-haiku-5-5")
    monkeypatch.setenv("FINANCIAL_REVIEWER_BEDROCK_ALLOWED_MODEL_IDS", "us.anthropic.claude-haiku-5-5")
    with pytest.raises(SystemExit):
        runner.select_settings("bedrock")


def test_bedrock_selection_accepts_the_approved_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINANCIAL_REVIEWER_MODEL_PROVIDER", "bedrock")
    monkeypatch.setenv("FINANCIAL_REVIEWER_BEDROCK_MODEL_ID", runner.APPROVED_BEDROCK_MODEL)
    monkeypatch.setenv("FINANCIAL_REVIEWER_BEDROCK_ALLOWED_MODEL_IDS", runner.APPROVED_BEDROCK_MODEL)
    assert runner.select_settings("bedrock").model_id == runner.APPROVED_BEDROCK_MODEL


def test_compare_counts_agreement_and_lists_disagreements() -> None:
    ollama = _summary("ollama", [("FDR-E2E-HP-001", "released", True), ("FDR-E2E-HP-002", "human_review", False)])
    bedrock = _summary("bedrock", [("FDR-E2E-HP-001", "released", True), ("FDR-E2E-HP-002", "released", True)])
    report = runner.compare(ollama, bedrock)
    assert report["cases"] == 2
    assert report["status_agreement"] == 1
    assert report["release_agreement"] == 1
    assert [item["case_id"] for item in report["disagreements"]] == ["FDR-E2E-HP-002"]


def test_compare_rejects_two_summaries_from_the_same_transport() -> None:
    one = _summary("ollama", [("FDR-E2E-HP-001", "released", True)])
    with pytest.raises(ValueError):
        runner.compare(one, one)


def test_compare_rejects_different_case_sets() -> None:
    ollama = _summary("ollama", [("FDR-E2E-HP-001", "released", True)])
    bedrock = _summary("bedrock", [("FDR-E2E-HP-002", "released", True)])
    with pytest.raises(ValueError):
        runner.compare(ollama, bedrock)


def test_compare_rejects_wrong_schema() -> None:
    ollama = _summary("ollama", [("FDR-E2E-HP-001", "released", True)])
    bedrock = dict(_summary("bedrock", [("FDR-E2E-HP-001", "released", True)]), schema="other")
    with pytest.raises(ValueError):
        runner.compare(ollama, bedrock)


def test_model_call_trail_names_failed_calls_with_closed_codes() -> None:
    from datetime import datetime, timedelta
    from types import SimpleNamespace

    start = datetime(2026, 1, 1)

    def span(stage: str, outcome: str, offset: int, reason: str | None, stop: str | None):
        return SimpleNamespace(
            stage=SimpleNamespace(value=stage),
            outcome=SimpleNamespace(value=outcome),
            started_at=start + timedelta(seconds=offset),
            span_id=f"{offset:016x}",
            causes=(SimpleNamespace(reason_code=reason),) if reason else (),
            details=SimpleNamespace(stop_reason=stop) if stop else None,
        )

    spans = [
        span("financial.income_review.agent.income_verification.model_call", "failed", 2, "model_decision_failed", "end_turn"),
        span("financial.income_review.agent.income_verification.model_call", "succeeded", 1, None, "tool_use"),
        span("financial.income_review.workflow", "succeeded", 0, None, None),
    ]
    assert runner._model_call_trail(spans) == [
        "income_verification:succeeded:-:tool_use",
        "income_verification:failed:model_decision_failed:end_turn",
    ]


def test_cases_are_paced_only_when_a_pause_is_requested(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from financial_reviewer.evals import golden_target

    sleeps: list[float] = []
    monkeypatch.setattr(golden_target.time, "sleep", sleeps.append)

    golden_target.run_task6_golden(runtime_root=tmp_path / "unpaced")
    assert sleeps == []

    golden_target.run_task6_golden(runtime_root=tmp_path / "paced", pause_between_cases_seconds=0.5)
    assert sleeps == [0.5] * 39


def test_live_runs_default_to_a_three_second_pause() -> None:
    assert runner.DEFAULT_PAUSE_SECONDS == 3.0


def test_negative_pause_is_rejected() -> None:
    with pytest.raises(SystemExit):
        runner.main(["--transport", "bedrock", "--output", "out.json", "--pause-seconds", "-1"])
