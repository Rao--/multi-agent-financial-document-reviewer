"""Command boundary for the tagged Task 6 golden-candidate dataset sync."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Literal, TypeAlias
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from financial_reviewer.evals.golden_dataset import (
    TASK6_GOLDEN_DATASET_NAME,
    Task6GoldenDatasetError,
    load_task6_golden_manifest,
)
from financial_reviewer.evals.langsmith_golden_dataset import (
    TASK6_GOLDEN_CANDIDATE_TAG,
    Task6GoldenDatasetSyncError,
    Task6GoldenDatasetSyncReceipt,
    synchronize_task6_golden_candidate,
)
from financial_reviewer.evals.langsmith_runtime import (
    LangSmithEvalConfigurationError,
    load_langsmith_eval_settings,
)


Task6GoldenDatasetCommandStatus: TypeAlias = Literal[
    "synchronized",
    "configuration_missing",
    "configuration_invalid",
    "manifest_invalid",
    "transport_rejected",
    "authentication_failed",
    "connection_timeout",
    "connection_failed",
    "rate_limited",
    "service_unavailable",
    "response_invalid",
    "dataset_contract_mismatch",
    "example_set_mismatch",
    "version_contract_mismatch",
    "write_failed",
    "verification_failed",
]


class Task6GoldenDatasetCommandResult(BaseModel):
    """Sanitized CLI result with no credentials or remote response content."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )

    result_schema_version: Literal["1"] = "1"
    status: Task6GoldenDatasetCommandStatus
    exit_code: Literal[0, 2, 3, 4]
    dataset_name: Literal["financial-reviewer-e2e-golden"] = (
        TASK6_GOLDEN_DATASET_NAME
    )
    version_tag: Literal["week4-tool-path-approved-candidate-v1"] = (
        TASK6_GOLDEN_CANDIDATE_TAG
    )
    dataset_id: UUID | None = None
    dataset_created: bool | None = None
    version_as_of: datetime | None = None
    version_tag_created: bool | None = None
    examples_created: int | None = Field(default=None, strict=True, ge=0, le=40)
    examples_updated: int | None = Field(default=None, strict=True, ge=0, le=40)
    examples_unchanged: int | None = Field(default=None, strict=True, ge=0, le=40)
    verified_example_count: Literal[40] | None = None

    @model_validator(mode="after")
    def require_closed_result_shape(self) -> "Task6GoldenDatasetCommandResult":
        operational = (
            self.dataset_id,
            self.dataset_created,
            self.version_as_of,
            self.version_tag_created,
            self.examples_created,
            self.examples_updated,
            self.examples_unchanged,
            self.verified_example_count,
        )
        if self.status == "synchronized":
            if self.exit_code != 0 or any(value is None for value in operational):
                raise ValueError("successful synchronization result is incomplete")
            return self
        if self.exit_code == 0 or any(value is not None for value in operational):
            raise ValueError("failed synchronization result contains unsafe state")
        return self


def _exit_code(
    status: Task6GoldenDatasetCommandStatus,
) -> Literal[0, 2, 3, 4]:
    if status == "synchronized":
        return 0
    if status in {
        "configuration_missing",
        "configuration_invalid",
        "manifest_invalid",
    }:
        return 2
    if status in {
        "dataset_contract_mismatch",
        "example_set_mismatch",
        "version_contract_mismatch",
        "verification_failed",
    }:
        return 3
    return 4


def _failure(
    status: Task6GoldenDatasetCommandStatus,
) -> Task6GoldenDatasetCommandResult:
    return Task6GoldenDatasetCommandResult(status=status, exit_code=_exit_code(status))


def _success(
    receipt: Task6GoldenDatasetSyncReceipt,
) -> Task6GoldenDatasetCommandResult:
    return Task6GoldenDatasetCommandResult(
        status="synchronized",
        exit_code=0,
        dataset_id=receipt.dataset_id,
        dataset_created=receipt.dataset_created,
        version_as_of=receipt.version_as_of,
        version_tag_created=receipt.version_tag_created,
        examples_created=receipt.examples_created,
        examples_updated=receipt.examples_updated,
        examples_unchanged=receipt.examples_unchanged,
        verified_example_count=receipt.verified_example_count,
    )


def run_task6_golden_dataset_sync(
    environ: Mapping[str, str] | None = None,
) -> Task6GoldenDatasetCommandResult:
    """Validate locally, synchronize the tagged version, and return one result."""

    try:
        manifest = load_task6_golden_manifest()
    except Task6GoldenDatasetError:
        return _failure("manifest_invalid")

    try:
        settings = load_langsmith_eval_settings(environ)
    except LangSmithEvalConfigurationError as exc:
        return _failure(exc.code)

    try:
        receipt = synchronize_task6_golden_candidate(
            settings=settings,
            manifest=manifest,
        )
    except Task6GoldenDatasetSyncError as exc:
        return _failure(exc.code)
    return _success(receipt)


def main(argv: Sequence[str] | None = None) -> int:
    """Print one sanitized JSON result; Task 6B accepts no arguments."""

    args = tuple(sys.argv[1:] if argv is None else argv)
    if args:
        result = _failure("configuration_invalid")
    else:
        result = run_task6_golden_dataset_sync()
    print(result.model_dump_json(exclude_none=True))
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "Task6GoldenDatasetCommandResult",
    "main",
    "run_task6_golden_dataset_sync",
]
