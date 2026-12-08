"""CLI for the Task 5 three-case LangSmith calibration experiment."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, TypeAlias
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from financial_reviewer.evals.langsmith_pilot_experiment import (
    TASK5_EXPERIMENT_NAME,
    Task5PilotExperimentError,
    Task5PilotExperimentReceipt,
    run_task5_pilot_experiment,
)
from financial_reviewer.evals.langsmith_runtime import (
    LangSmithEvalConfigurationError,
    load_langsmith_eval_settings,
)
from financial_reviewer.evals.pilot_dataset import TASK4_PILOT_DATASET_NAME
from financial_reviewer.evals.pilot_target import (
    Task5PilotTargetError,
    run_task5_pilot,
)


Task5PilotExperimentCommandStatus: TypeAlias = Literal[
    "completed",
    "completed_with_findings",
    "configuration_missing",
    "configuration_invalid",
    "local_execution_failed",
    "pilot_invalid",
    "trace_not_eligible",
    "dataset_not_found",
    "dataset_contract_mismatch",
    "example_set_mismatch",
    "experiment_contract_mismatch",
    "transport_rejected",
    "authentication_failed",
    "connection_timeout",
    "connection_failed",
    "rate_limited",
    "service_unavailable",
    "upload_failed",
    "verification_failed",
]


class Task5PilotExperimentCommandResult(BaseModel):
    """Sanitized command result; findings do not make calibration infrastructure fail."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )

    result_schema_version: Literal["1"] = "1"
    status: Task5PilotExperimentCommandStatus
    exit_code: Literal[0, 2, 3, 4]
    experiment_name: Literal["week4-calibration-v1"] = TASK5_EXPERIMENT_NAME
    dataset_name: Literal["financial-reviewer-e2e-golden"] = (
        TASK4_PILOT_DATASET_NAME
    )
    experiment_id: UUID | None = None
    dataset_id: UUID | None = None
    evaluated_case_count: int = Field(default=0, strict=True, ge=0, le=3)
    uploaded_case_count: int = Field(default=0, strict=True, ge=0, le=3)
    uploaded_span_count: int = Field(default=0, strict=True, ge=0, le=171)
    run_feedback_count: int = Field(default=0, strict=True, ge=0, le=18)
    project_feedback_count: int = Field(default=0, strict=True, ge=0, le=1)
    quality_failure_count: int = Field(default=0, strict=True, ge=0, le=3)
    false_release_count: int = Field(default=0, strict=True, ge=0, le=3)


def _failure(
    status: Task5PilotExperimentCommandStatus,
    *,
    evaluated_case_count: int = 0,
    quality_failure_count: int = 0,
    false_release_count: int = 0,
) -> Task5PilotExperimentCommandResult:
    if status in {"configuration_missing", "configuration_invalid"}:
        exit_code: Literal[2, 3, 4] = 2
    elif status in {"local_execution_failed", "pilot_invalid", "trace_not_eligible"}:
        exit_code = 3
    else:
        exit_code = 4
    return Task5PilotExperimentCommandResult(
        status=status,
        exit_code=exit_code,
        evaluated_case_count=evaluated_case_count,
        quality_failure_count=quality_failure_count,
        false_release_count=false_release_count,
    )


def _success(
    receipt: Task5PilotExperimentReceipt,
    *,
    quality_failure_count: int,
) -> Task5PilotExperimentCommandResult:
    status: Task5PilotExperimentCommandStatus = (
        "completed_with_findings" if quality_failure_count else "completed"
    )
    return Task5PilotExperimentCommandResult(
        status=status,
        exit_code=0,
        experiment_id=receipt.experiment_id,
        dataset_id=receipt.dataset_id,
        evaluated_case_count=3,
        uploaded_case_count=receipt.uploaded_case_count,
        uploaded_span_count=receipt.uploaded_span_count,
        run_feedback_count=receipt.run_feedback_count,
        project_feedback_count=receipt.project_feedback_count,
        quality_failure_count=quality_failure_count,
        false_release_count=receipt.false_release_count,
    )


def _run_with_root(
    *,
    settings: object,
    runtime_root: Path,
) -> Task5PilotExperimentCommandResult:
    try:
        pilot = run_task5_pilot(runtime_root=runtime_root)
    except Task5PilotTargetError:
        return _failure("local_execution_failed")
    quality_failures = sum(not case.evaluation.quality_pass for case in pilot.cases)
    try:
        receipt = run_task5_pilot_experiment(
            settings=settings,  # type: ignore[arg-type]
            pilot_run=pilot,
        )
    except Task5PilotExperimentError as exc:
        return _failure(
            exc.code,
            evaluated_case_count=3,
            quality_failure_count=quality_failures,
            false_release_count=pilot.aggregate.false_release_count,
        )
    return _success(receipt, quality_failure_count=quality_failures)


def run_task5_pilot_experiment_command(
    environ: Mapping[str, str] | None = None,
    *,
    runtime_root: Path | None = None,
) -> Task5PilotExperimentCommandResult:
    """Evaluate all cases locally, then open the explicit LangSmith boundary."""

    try:
        settings = load_langsmith_eval_settings(environ)
    except LangSmithEvalConfigurationError as exc:
        return _failure(exc.code)
    if runtime_root is not None:
        return _run_with_root(settings=settings, runtime_root=runtime_root)
    with TemporaryDirectory(prefix="financial-reviewer-task5c-") as directory:
        return _run_with_root(settings=settings, runtime_root=Path(directory))


def main(argv: Sequence[str] | None = None) -> int:
    args = tuple(sys.argv[1:] if argv is None else argv)
    if args:
        result = _failure("configuration_invalid")
    else:
        result = run_task5_pilot_experiment_command()
    print(result.model_dump_json(exclude_none=True))
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "Task5PilotExperimentCommandResult",
    "main",
    "run_task5_pilot_experiment_command",
]
