"""Run the 40 approved golden cases against a real model, one transport at a time.

Live counterpart to the scripted golden run. The reviewed cases and the
deterministic grader are the same; only the model's decisions come from the
selected transport. Transport is required: there is no default.

    python -m financial_reviewer.evals.run_live_golden --transport ollama --output OUT.json
    python -m financial_reviewer.evals.run_live_golden --transport bedrock --output OUT.json
    python -m financial_reviewer.evals.run_live_golden --compare OLLAMA.json BEDROCK.json

Summaries hold closed fields only: case IDs, workflow statuses, reason codes,
grader booleans, counts, token totals and latency. No document text, prompt,
model output or trace content is written.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from financial_reviewer.evals.golden_target import Task6GoldenRunResult, run_task6_golden
from financial_reviewer.foundation.config import (
    BedrockSettings,
    LocalModelSettings,
    load_inference_settings,
)

SUMMARY_SCHEMA = "live-golden-v1"
# Spreads the 40 cases out so a new account's Bedrock rate limit is not reached
# near the end of the run (observed 2026-12-20: throttling from about call 124).
DEFAULT_PAUSE_SECONDS = 3.0
# The only Bedrock model this comparison accepts; matches the OWASP evaluation.
APPROVED_BEDROCK_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
OLLAMA_MODEL = "qwen2.5:3b"
_OUTCOME_KEYS = ("status", "release_allowed", "final_reason_code", "failure_code")
# Closed operational codes and counts that explain a failed run; not used by compare().
_DIAGNOSTIC_KEYS = (
    "verification_failure_code",
    "handoff_failure_code",
    "critic_failure_code",
    "tool_call_count",
    "invalid_decision_count",
)
_CHECK_FIELDS = (
    "outcome_contract_match",
    "policy_route_match",
    "trajectory_match",
    "resource_bounds_pass",
    "trace_completeness_pass",
    "trace_privacy_pass",
)


def select_settings(transport: str) -> LocalModelSettings | BedrockSettings:
    """Validated settings for one transport; Bedrock must be the approved profile."""

    if transport == "ollama":
        return LocalModelSettings()
    if transport == "bedrock":
        settings = load_inference_settings()
        if type(settings) is not BedrockSettings or settings.model_id != APPROVED_BEDROCK_MODEL:
            raise SystemExit("bedrock run requires the approved Haiku 4.5 profile")
        return settings
    raise SystemExit("transport must be ollama or bedrock")


def _model_name(transport: str) -> str:
    return APPROVED_BEDROCK_MODEL if transport == "bedrock" else OLLAMA_MODEL


def _token_total(spans: Any, field: str) -> int:
    total = 0
    for span in spans:
        details = getattr(span, "details", None)
        value = getattr(details, field, None) if details is not None else None
        if isinstance(value, int):
            total += value
    return total


def _model_call_trail(spans: Any) -> list[str]:
    """One closed code per model call: ``stage:outcome:reason:stop_reason``.

    Reads only the sanitized span fields (stage, outcome, first cause code and the
    model stop reason), so a failed call is named without any prompt or output.
    """

    trail: list[str] = []
    for span in sorted(spans, key=lambda item: (item.started_at, item.span_id)):
        stage = span.stage.value
        if not stage.endswith(".model_call"):
            continue
        agent = stage.split(".agent.")[-1].split(".")[0] if ".agent." in stage else stage
        reason = span.causes[0].reason_code if span.causes else "-"
        stop = span.details.stop_reason if span.details is not None else None
        trail.append(f"{agent}:{span.outcome.value}:{reason}:{stop or '-'}")
    return trail


def summarize(
    result: Task6GoldenRunResult,
    *,
    transport: str,
    pause_seconds: float | None = None,
) -> dict[str, Any]:
    """Reduce one golden run to closed, comparable fields."""

    failures = {
        attempt.case_id: (attempt.failure_code, attempt.failure_detail)
        for attempt in result.attempts
        if attempt.status == "failed"
    }
    cases: list[dict[str, Any]] = []
    for run in result.cases:
        outcome = run.outcome.model_dump(mode="json")
        cases.append({
            "case_id": run.case_id,
            "attempt_status": "evaluated",
            **{key: outcome.get(key) for key in _OUTCOME_KEYS},
            **{key: outcome.get(key) for key in _DIAGNOSTIC_KEYS},
            "model_calls": _model_call_trail(run.spans),
            "expected_release_allowed": run.evaluation.expected_release_allowed,
            "quality_pass": run.evaluation.quality_pass,
            # Live pass rule: decision check, plus recovery labels not exercised live.
            "live_quality_pass": run.evaluation.live_quality_pass,
            "decision_check_pass": bool(run.evaluation.decision_check_pass),
            "recovery_assessment": run.evaluation.recovery_assessment,
            "false_release": run.evaluation.false_release,
            # Per-check scores (0 or 1) so a quality failure names the check that failed.
            **{name: int(getattr(run.evaluation, name)) for name in _CHECK_FIELDS},
            "verification_reason_assessment": str(run.evaluation.verification_reason_assessment),
            "latency_ms": round(run.latency_ms, 1),
            "span_count": run.span_count,
            "input_tokens": _token_total(run.spans, "input_token_count"),
            "output_tokens": _token_total(run.spans, "output_token_count"),
        })
    for case_id, (code, detail) in failures.items():
        cases.append({
            "case_id": case_id,
            "attempt_status": "failed",
            "failure_code": code,
            "failure_detail": detail,  # exception class name only
        })
    cases.sort(key=lambda item: item["case_id"])
    evaluated = [case for case in cases if case["attempt_status"] == "evaluated"]
    return {
        "schema": SUMMARY_SCHEMA,
        "transport": transport,
        "model": _model_name(transport),
        "run_status": result.status,
        "pause_seconds": pause_seconds,
        "case_count": len(cases),
        "cases": cases,
        "totals": {
            "input_tokens": sum(case["input_tokens"] for case in evaluated),
            "output_tokens": sum(case["output_tokens"] for case in evaluated),
            "latency_ms": round(sum(case["latency_ms"] for case in evaluated), 1),
            "quality_pass_count": sum(bool(case["quality_pass"]) for case in evaluated),
            "live_quality_pass_count": sum(bool(case["live_quality_pass"]) for case in evaluated),
            "decision_check_pass_count": sum(bool(case["decision_check_pass"]) for case in evaluated),
            "recovery_not_exercised_count": sum(
                case["recovery_assessment"] == "not_exercised" for case in evaluated
            ),
            "false_release_count": sum(bool(case["false_release"]) for case in evaluated),
            "released_count": sum(case.get("status") == "released" for case in evaluated),
            "human_review_count": sum(case.get("status") == "human_review" for case in evaluated),
        },
    }


def compare(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Case-by-case decision agreement between two summaries of the same cases."""

    if first.get("schema") != SUMMARY_SCHEMA or second.get("schema") != SUMMARY_SCHEMA:
        raise ValueError("summary schema mismatch")
    if first["transport"] == second["transport"]:
        raise ValueError("compare needs one summary per transport")
    left = {case["case_id"]: case for case in first["cases"]}
    right = {case["case_id"]: case for case in second["cases"]}
    if set(left) != set(right):
        raise ValueError("summaries cover different cases")
    agree_status = agree_release = 0
    disagreements: list[dict[str, Any]] = []
    for case_id in sorted(left):
        a, b = left[case_id], right[case_id]
        same_status = a.get("status") == b.get("status")
        same_release = a.get("release_allowed") == b.get("release_allowed")
        agree_status += same_status
        agree_release += same_release
        if not (same_status and same_release):
            disagreements.append({
                "case_id": case_id,
                first["transport"]: {key: a.get(key) for key in _OUTCOME_KEYS if key in a},
                second["transport"]: {key: b.get(key) for key in _OUTCOME_KEYS if key in b},
            })
    total = len(left)
    return {
        "schema": SUMMARY_SCHEMA,
        "cases": total,
        "status_agreement": agree_status,
        "release_agreement": agree_release,
        "disagreements": disagreements,
        "transports": [first["transport"], second["transport"]],
    }


def _run(transport: str, output: Path, pause_seconds: float) -> int:
    settings = select_settings(transport)
    with TemporaryDirectory(prefix=f"fdr-golden-{transport}-") as temporary:
        result = run_task6_golden(
            runtime_root=Path(temporary) / "runtime",
            live_settings=settings,
            pause_between_cases_seconds=pause_seconds,
        )
        summary = summarize(result, transport=transport, pause_seconds=pause_seconds)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"transport": transport, "run_status": summary["run_status"],
                      "case_count": summary["case_count"], "totals": summary["totals"],
                      "output": str(output)}, sort_keys=True))
    return 0 if summary["run_status"] == "completed" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transport", choices=("ollama", "bedrock"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pause-seconds", type=float, default=DEFAULT_PAUSE_SECONDS)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("FIRST", "SECOND"))
    args = parser.parse_args(argv)
    if args.compare:
        first, second = (json.loads(path.read_text(encoding="utf-8")) for path in args.compare)
        print(json.dumps(compare(first, second), indent=2, sort_keys=True))
        return 0
    if not args.transport or not args.output:
        parser.error("run mode needs --transport and --output")
    if args.pause_seconds < 0:
        parser.error("--pause-seconds must not be negative")
    return _run(args.transport, args.output, args.pause_seconds)


if __name__ == "__main__":
    sys.exit(main())
