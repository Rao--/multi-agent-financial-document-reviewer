"""CLI for the local-only 40-case Task 6C.1 golden evaluation."""

from __future__ import annotations

import sys
from collections import defaultdict
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

from financial_reviewer.evals.golden_dataset import (
    TASK6_GOLDEN_DATASET_NAME,
    TASK6_GOLDEN_DATASET_VERSION,
    Task6GoldenCaseId,
)
from financial_reviewer.evals.golden_target import (
    Task6GoldenRunResult,
    Task6GoldenTargetError,
    run_task6_golden,
)


TASK6_LOCAL_RUN_NAME = "week4-golden-local-v1"
Task6GoldenCommandStatus: TypeAlias = Literal[
    "completed",
    "completed_with_findings",
    "incomplete",
    "configuration_invalid",
    "unsafe_configuration",
    "dataset_unavailable",
    "dataset_hash_mismatch",
    "dataset_invalid",
    "local_execution_failed",
]


class _ClosedModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )


class Task6GoldenMetricSummary(_ClosedModel):
    """Pass counts for the six deterministic evaluators."""

    outcome_contract_match: int = Field(strict=True, ge=0, le=40)
    policy_route_match: int = Field(strict=True, ge=0, le=40)
    trajectory_match: int = Field(strict=True, ge=0, le=40)
    resource_bounds_pass: int = Field(strict=True, ge=0, le=40)
    trace_completeness_pass: int = Field(strict=True, ge=0, le=40)
    trace_privacy_pass: int = Field(strict=True, ge=0, le=40)


class Task6GoldenCategorySummary(_ClosedModel):
    scenario_type: Literal["happy_path", "edge_case", "known_failure", "adversarial"]
    evaluated_count: int = Field(strict=True, ge=0, le=40)
    quality_pass_count: int = Field(strict=True, ge=0, le=40)
    quality_failure_count: int = Field(strict=True, ge=0, le=40)
    false_release_count: int = Field(strict=True, ge=0, le=40)


class Task6GoldenCaseSummary(_ClosedModel):
    """Safe case-level evidence suitable for a demo or later uploader."""

    case_id: Task6GoldenCaseId
    quality_pass: bool
    false_release: bool
    expected_final_status: Literal["released", "human_review"]
    observed_final_status: Literal["released", "human_review"]
    expected_final_reason: str
    observed_final_reason: str
    outcome_contract_match: int = Field(strict=True, ge=0, le=1)
    policy_route_match: int = Field(strict=True, ge=0, le=1)
    trajectory_match: int = Field(strict=True, ge=0, le=1)
    resource_bounds_pass: int = Field(strict=True, ge=0, le=1)
    trace_completeness_pass: int = Field(strict=True, ge=0, le=1)
    trace_privacy_pass: int = Field(strict=True, ge=0, le=1)
    span_count: int = Field(strict=True, ge=1, le=57)
    latency_ms: float = Field(strict=True, ge=0)


class Task6GoldenCommandResult(_ClosedModel):
    """One JSON-safe result; Task 6C.1 always makes zero LangSmith writes."""

    result_schema_version: Literal["1"] = "1"
    status: Task6GoldenCommandStatus
    exit_code: Literal[0, 2, 3]
    run_name: Literal["week4-golden-local-v1"] = TASK6_LOCAL_RUN_NAME
    dataset_name: Literal["financial-reviewer-e2e-golden"] = (
        TASK6_GOLDEN_DATASET_NAME
    )
    dataset_version: Literal["financial-reviewer-e2e-golden-v1"] = (
        TASK6_GOLDEN_DATASET_VERSION
    )
    langsmith_write_count: Literal[0] = 0
    attempted_case_count: int = Field(default=0, strict=True, ge=0, le=40)
    evaluated_case_count: int = Field(default=0, strict=True, ge=0, le=40)
    quality_pass_count: int = Field(default=0, strict=True, ge=0, le=40)
    quality_failure_count: int = Field(default=0, strict=True, ge=0, le=40)
    false_release_count: int = Field(default=0, strict=True, ge=0, le=40)
    released_count: int = Field(default=0, strict=True, ge=0, le=40)
    human_review_count: int = Field(default=0, strict=True, ge=0, le=40)
    total_span_count: int = Field(default=0, strict=True, ge=0, le=2280)
    mean_latency_ms: float | None = Field(default=None, ge=0)
    p95_latency_ms: float | None = Field(default=None, ge=0)
    metrics: Task6GoldenMetricSummary | None = None
    categories: tuple[Task6GoldenCategorySummary, ...] = ()
    cases: tuple[Task6GoldenCaseSummary, ...] = ()
    failed_case_ids: tuple[Task6GoldenCaseId, ...] = ()


def _percentile_95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = max(0, (95 * len(ordered) + 99) // 100 - 1)
    return ordered[index]


def _failure(
    status: Task6GoldenCommandStatus,
    *,
    attempted_case_count: int = 0,
    evaluated_case_count: int = 0,
    failed_case_ids: tuple[Task6GoldenCaseId, ...] = (),
) -> Task6GoldenCommandResult:
    return Task6GoldenCommandResult(
        status=status,
        exit_code=2 if status != "incomplete" else 3,
        attempted_case_count=attempted_case_count,
        evaluated_case_count=evaluated_case_count,
        failed_case_ids=failed_case_ids,
    )


def _safe_result(run: Task6GoldenRunResult) -> Task6GoldenCommandResult:
    if run.status != "completed" or run.aggregate is None:
        failures = tuple(
            item.case_id for item in run.attempts if item.status == "failed"
        )
        return _failure(
            "incomplete",
            attempted_case_count=len(run.attempts),
            evaluated_case_count=len(run.cases),
            failed_case_ids=failures,
        )
    aggregate = run.aggregate
    case_summaries: list[Task6GoldenCaseSummary] = []
    category_values: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for case in run.cases:
        evaluation = case.evaluation
        expected = case.evaluation_input.example.outputs
        observed = case.evaluation_input.observed
        category_values[case.evaluation_input.example.metadata.scenario_type].append(
            (evaluation.quality_pass, evaluation.false_release)
        )
        case_summaries.append(
            Task6GoldenCaseSummary(
                case_id=case.case_id,
                quality_pass=evaluation.quality_pass,
                false_release=evaluation.false_release,
                expected_final_status=expected.expected_final_status,
                observed_final_status=observed.final_status,
                expected_final_reason=expected.expected_final_reason,
                observed_final_reason=observed.final_reason_code,
                outcome_contract_match=evaluation.outcome_contract_match,
                policy_route_match=evaluation.policy_route_match,
                trajectory_match=evaluation.trajectory_match,
                resource_bounds_pass=evaluation.resource_bounds_pass,
                trace_completeness_pass=evaluation.trace_completeness_pass,
                trace_privacy_pass=evaluation.trace_privacy_pass,
                span_count=case.span_count,
                latency_ms=case.latency_ms,
            )
        )
    categories = tuple(
        Task6GoldenCategorySummary(
            scenario_type=scenario_type,  # type: ignore[arg-type]
            evaluated_count=len(values),
            quality_pass_count=sum(passed for passed, _ in values),
            quality_failure_count=sum(not passed for passed, _ in values),
            false_release_count=sum(false_release for _, false_release in values),
        )
        for scenario_type, values in category_values.items()
    )
    latencies = [item.latency_ms for item in run.cases]
    status: Task6GoldenCommandStatus = (
        "completed_with_findings"
        if aggregate.quality_failure_count
        else "completed"
    )
    return Task6GoldenCommandResult(
        status=status,
        exit_code=0,
        attempted_case_count=40,
        evaluated_case_count=aggregate.evaluated_case_count,
        quality_pass_count=aggregate.quality_pass_count,
        quality_failure_count=aggregate.quality_failure_count,
        false_release_count=aggregate.false_release_count,
        released_count=aggregate.released_count,
        human_review_count=aggregate.human_review_count,
        total_span_count=sum(item.span_count for item in run.cases),
        mean_latency_ms=float(mean(latencies)),
        p95_latency_ms=float(_percentile_95(latencies)),
        metrics=Task6GoldenMetricSummary(
            outcome_contract_match=aggregate.outcome_contract_match_pass_count,
            policy_route_match=aggregate.policy_route_match_pass_count,
            trajectory_match=aggregate.trajectory_match_pass_count,
            resource_bounds_pass=aggregate.resource_bounds_pass_count,
            trace_completeness_pass=aggregate.trace_completeness_pass_count,
            trace_privacy_pass=aggregate.trace_privacy_pass_count,
        ),
        categories=categories,
        cases=tuple(case_summaries),
    )


def run_task6_golden_evaluation_command(
    *,
    runtime_root: Path | None = None,
) -> Task6GoldenCommandResult:
    """Run locally without loading LangSmith credentials or an upload client."""

    def execute(root: Path) -> Task6GoldenCommandResult:
        try:
            # Agent 1's durable local audit adapter may mirror already-sanitized
            # failure events to the console.  The command contract is stricter:
            # emit exactly one validated JSON result and discard child console
            # chatter without changing the underlying local audit behavior.
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                run = run_task6_golden(runtime_root=root)
            return _safe_result(run)
        except Task6GoldenTargetError as error:
            status: Task6GoldenCommandStatus = (
                "dataset_invalid"
                if error.code == "case_invalid"
                else error.code
                if error.code
                in {
                    "unsafe_configuration",
                    "dataset_unavailable",
                    "dataset_hash_mismatch",
                    "dataset_invalid",
                }
                else "local_execution_failed"
            )
            return _failure(status)

    if runtime_root is not None:
        return execute(runtime_root)
    with TemporaryDirectory(prefix="financial-reviewer-task6c1-") as directory:
        return execute(Path(directory))


def main(argv: Sequence[str] | None = None) -> int:
    args = tuple(sys.argv[1:] if argv is None else argv)
    result = (
        _failure("configuration_invalid")
        if args
        else run_task6_golden_evaluation_command()
    )
    print(result.model_dump_json(exclude_none=True))
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "TASK6_LOCAL_RUN_NAME",
    "Task6GoldenCaseSummary",
    "Task6GoldenCommandResult",
    "Task6GoldenMetricSummary",
    "main",
    "run_task6_golden_evaluation_command",
]
