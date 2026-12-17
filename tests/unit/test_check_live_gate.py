"""Tests for the live golden release gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from financial_reviewer.evals.check_live_gate import evaluate_gate, main


def _summary(**changes) -> dict:
    cases = [{"case_id": f"FDR-E2E-HP-{n:03d}", "false_release": False} for n in range(38)]
    cases += [
        {"case_id": "FDR-E2E-KNOWN-004", "false_release": True},
        {"case_id": "FDR-E2E-KNOWN-006", "false_release": True},
    ]
    summary = {
        "schema": "live-golden-v1",
        "transport": "bedrock",
        "run_status": "completed",
        "case_count": 40,
        "cases": cases,
        "totals": {"live_quality_pass_count": 38},
    }
    summary.update(changes)
    return summary


def test_the_recorded_baseline_passes() -> None:
    assert evaluate_gate(_summary()) == []


@pytest.mark.parametrize(
    ("changes", "condition"),
    [
        ({"run_status": "incomplete"}, "run_incomplete"),
        ({"transport": "ollama"}, "transport_is_not_bedrock"),
        ({"case_count": 39}, "case_count_changed"),
        ({"totals": {"live_quality_pass_count": 37}}, "live_quality_below_baseline"),
    ],
)
def test_each_regression_fails_with_its_own_condition(changes, condition) -> None:
    assert condition in evaluate_gate(_summary(**changes))


def test_a_new_false_release_fails_even_when_the_pass_count_holds() -> None:
    summary = _summary()
    summary["cases"][0]["false_release"] = True

    assert evaluate_gate(summary) == ["new_false_release"]


def test_an_unknown_schema_fails_closed() -> None:
    assert evaluate_gate(_summary(schema="live-golden-v2")) == ["unexpected_summary_schema"]


def test_the_command_reports_the_verdict_through_its_exit_code(
    tmp_path: Path, capsys
) -> None:
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(_summary()))
    bad.write_text(json.dumps(_summary(run_status="incomplete")))

    assert main([str(good)]) == 0
    assert json.loads(capsys.readouterr().out)["gate"] == "passed"
    assert main([str(bad)]) == 1
    assert json.loads(capsys.readouterr().out)["failed_conditions"] == ["run_incomplete"]
    assert main([str(tmp_path / "missing.json")]) == 2
    assert main([]) == 2
