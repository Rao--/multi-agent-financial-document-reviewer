"""CLI for the immutable 40-case LangSmith release-candidate experiment."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, TypeAlias
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from financial_reviewer.evals.golden_dataset import (
    TASK6_GOLDEN_DATASET_NAME,
    TASK6_GOLDEN_DATASET_VERSION,
)
from financial_reviewer.evals.golden_target import (
    Task6GoldenTargetError,
    run_task6_golden,
)
from financial_reviewer.evals.langsmith_golden_dataset import (
    TASK6_GOLDEN_CANDIDATE_TAG,
)
from financial_reviewer.evals.langsmith_release_candidate_experiment import (
    RELEASE_CANDIDATE_EXPECTED_SPAN_COUNT,
    RELEASE_CANDIDATE_EXPERIMENT_NAME,
    ReleaseCandidateExperimentError,
    ReleaseCandidateExperimentReceipt,
    run_release_candidate_experiment,
)
from financial_reviewer.evals.langsmith_runtime import (
    LangSmithEvalConfigurationError,
    load_langsmith_eval_settings,
)


ReleaseCandidateCommandStatus: TypeAlias = Literal[
    "completed",
    "configuration_missing",
    "configuration_invalid",
    "local_execution_failed",
    "golden_invalid",
    "trace_not_exportable",
    "dataset_contract_mismatch",
    "experiment_contract_mismatch",
    "transport_rejected",
    "authentication_failed",
    "connection_timeout",
    "connection_failed",
    "rate_limited",
    "service_unavailable",
    "upload_failed",
    "feedback_failed",
    "verification_failed",
]


class ReleaseCandidateCommandResult(BaseModel):
    """One sanitized JSON result containing only aggregate release evidence."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )

    result_schema_version: Literal["1"] = "1"
    status: ReleaseCandidateCommandStatus
    exit_code: Literal[0, 2, 3, 4]
    experiment_name: Literal["week4-release-candidate-v1"] = (
        RELEASE_CANDIDATE_EXPERIMENT_NAME
    )
    dataset_name: Literal["financial-reviewer-e2e-golden"] = (
        TASK6_GOLDEN_DATASET_NAME
    )
    dataset_version: Literal["financial-reviewer-e2e-golden-v1"] = (
        TASK6_GOLDEN_DATASET_VERSION
    )
    dataset_version_tag: Literal["week4-tool-path-approved-candidate-v1"] = (
        TASK6_GOLDEN_CANDIDATE_TAG
    )
    experiment_id: UUID | None = None
    dataset_id: UUID | None = None
    evaluated_case_count: int = Field(default=0, strict=True, ge=0, le=40)
    uploaded_case_count: int = Field(default=0, strict=True, ge=0, le=40)
    uploaded_span_count: int = Field(
        default=0,
        strict=True,
        ge=0,
        le=RELEASE_CANDIDATE_EXPECTED_SPAN_COUNT,
    )
    run_feedback_count: int = Field(default=0, strict=True, ge=0, le=240)
    project_feedback_count: int = Field(default=0, strict=True, ge=0, le=1)
    quality_failure_count: int = Field(default=0, strict=True, ge=0, le=40)
    false_release_count: int = Field(default=0, strict=True, ge=0, le=40)


def _failure(
    status: ReleaseCandidateCommandStatus,
    *,
    evaluated_case_count: int = 0,
    quality_failure_count: int = 0,
    false_release_count: int = 0,
) -> ReleaseCandidateCommandResult:
    if status in {"configuration_missing", "configuration_invalid"}:
        exit_code: Literal[2, 3, 4] = 2
    elif status in {
        "local_execution_failed",
        "golden_invalid",
        "trace_not_exportable",
    }:
        exit_code = 3
    else:
        exit_code = 4
    return ReleaseCandidateCommandResult(
        status=status,
        exit_code=exit_code,
        evaluated_case_count=evaluated_case_count,
        quality_failure_count=quality_failure_count,
        false_release_count=false_release_count,
    )


def _success(
    receipt: ReleaseCandidateExperimentReceipt,
) -> ReleaseCandidateCommandResult:
    return ReleaseCandidateCommandResult(
        status="completed",
        exit_code=0,
        experiment_id=receipt.experiment_id,
        dataset_id=receipt.dataset_id,
        evaluated_case_count=receipt.evaluated_case_count,
        uploaded_case_count=receipt.uploaded_case_count,
        uploaded_span_count=receipt.uploaded_span_count,
        run_feedback_count=receipt.run_feedback_count,
        project_feedback_count=receipt.project_feedback_count,
        quality_failure_count=receipt.quality_finding_count,
        false_release_count=receipt.false_release_count,
    )


def _run_with_root(
    *,
    environ: Mapping[str, str] | None,
    runtime_root: Path,
) -> ReleaseCandidateCommandResult:
    # The release gate is evaluated locally before settings are loaded or any
    # LangSmith client is constructed.
    try:
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            golden_run = run_task6_golden(runtime_root=runtime_root)
    except Task6GoldenTargetError:
        return _failure("local_execution_failed")
    except Exception:
        return _failure("local_execution_failed")

    evaluated = len(golden_run.cases)
    aggregate = golden_run.aggregate
    quality_failures = aggregate.quality_failure_count if aggregate else 0
    false_releases = aggregate.false_release_count if aggregate else 0
    if (
        golden_run.status != "completed"
        or evaluated != 40
        or aggregate is None
        or quality_failures != 0
        or false_releases != 0
    ):
        return _failure(
            "golden_invalid",
            evaluated_case_count=evaluated,
            quality_failure_count=quality_failures,
            false_release_count=false_releases,
        )

    try:
        settings = load_langsmith_eval_settings(environ)
    except LangSmithEvalConfigurationError as exc:
        return _failure(
            exc.code,
            evaluated_case_count=evaluated,
            quality_failure_count=quality_failures,
            false_release_count=false_releases,
        )
    try:
        receipt = run_release_candidate_experiment(
            settings=settings,
            golden_run=golden_run,
        )
    except ReleaseCandidateExperimentError as exc:
        return _failure(
            exc.code,
            evaluated_case_count=evaluated,
            quality_failure_count=quality_failures,
            false_release_count=false_releases,
        )
    return _success(receipt)


def run_release_candidate_experiment_command(
    environ: Mapping[str, str] | None = None,
    *,
    runtime_root: Path | None = None,
) -> ReleaseCandidateCommandResult:
    """Evaluate all 40 cases locally, then publish only a clean result."""

    if runtime_root is not None:
        return _run_with_root(environ=environ, runtime_root=runtime_root)
    with TemporaryDirectory(prefix="financial-reviewer-release-candidate-") as directory:
        return _run_with_root(environ=environ, runtime_root=Path(directory))


def main(argv: Sequence[str] | None = None) -> int:
    args = tuple(sys.argv[1:] if argv is None else argv)
    result = (
        _failure("configuration_invalid")
        if args
        else run_release_candidate_experiment_command()
    )
    print(result.model_dump_json(exclude_none=True))
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ReleaseCandidateCommandResult",
    "main",
    "run_release_candidate_experiment_command",
]
