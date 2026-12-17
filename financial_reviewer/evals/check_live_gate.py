"""Decide whether a live golden run is good enough to release.

Reads the summary written by ``run_live_golden`` and exits 0 only if the run
completed and is no worse than the recorded Bedrock baseline.  Prints a closed,
content-free verdict.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

# Baseline from the 2026-12-16 Bedrock Haiku 4.5 runs: 38 of 40 cases pass the live
# rule, and the only false releases are the two known model errors.
MIN_LIVE_QUALITY_PASSES: Final[int] = 38
KNOWN_FALSE_RELEASES: Final[frozenset[str]] = frozenset(
    {"FDR-E2E-KNOWN-004", "FDR-E2E-KNOWN-006"}
)
EXPECTED_CASES: Final[int] = 40
SUMMARY_SCHEMA: Final[str] = "live-golden-v1"


def evaluate_gate(summary: dict[str, Any]) -> list[str]:
    """Return the failed conditions; an empty list means the gate passes."""

    failures: list[str] = []
    if summary.get("schema") != SUMMARY_SCHEMA:
        return ["unexpected_summary_schema"]
    if summary.get("transport") != "bedrock":
        failures.append("transport_is_not_bedrock")
    if summary.get("run_status") != "completed":
        failures.append("run_incomplete")
    if summary.get("case_count") != EXPECTED_CASES:
        failures.append("case_count_changed")
    totals = summary.get("totals", {})
    if totals.get("live_quality_pass_count", 0) < MIN_LIVE_QUALITY_PASSES:
        failures.append("live_quality_below_baseline")
    false_releases = {
        case["case_id"]
        for case in summary.get("cases", [])
        if case.get("false_release") is True
    }
    if not false_releases <= KNOWN_FALSE_RELEASES:
        failures.append("new_false_release")
    return failures


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 1:
        print(json.dumps({"error": "usage: check_live_gate SUMMARY.json"}), file=sys.stderr)
        return 2
    try:
        summary = json.loads(Path(arguments[0]).read_text(encoding="utf-8"))
        failures = evaluate_gate(summary)
    except (OSError, ValueError, AttributeError, TypeError, KeyError):
        print(json.dumps({"error": "unreadable_summary"}), file=sys.stderr)
        return 2
    print(json.dumps({"gate": "failed" if failures else "passed", "failed_conditions": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
