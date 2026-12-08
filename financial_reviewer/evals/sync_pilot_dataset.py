"""Command boundary for the Task 4 three-case LangSmith dataset sync."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from typing import Literal, TypeAlias
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from financial_reviewer.evals.langsmith_dataset import (
    Task4DatasetSyncError,
    Task4DatasetSyncReceipt,
    synchronize_task4_pilot_dataset,
)
from financial_reviewer.evals.langsmith_runtime import (
    LangSmithEvalConfigurationError,
    load_langsmith_eval_settings,
)
from financial_reviewer.evals.pilot_dataset import (
    TASK4_PILOT_DATASET_NAME,
    Task4PilotDatasetError,
    load_task4_pilot_manifest,
)


Task4DatasetCommandStatus: TypeAlias = Literal[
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
    "write_failed",
    "verification_failed",
]


class Task4DatasetCommandResult(BaseModel):
    """Sanitized CLI result with no credential or remote response text."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )

    result_schema_version: Literal["1"] = "1"
    status: Task4DatasetCommandStatus
    exit_code: Literal[0, 2, 3, 4]
    dataset_name: Literal["financial-reviewer-e2e-golden"] = (
        TASK4_PILOT_DATASET_NAME
    )
    dataset_id: UUID | None = None
    dataset_created: bool | None = None
    examples_created: int | None = Field(default=None, strict=True, ge=0, le=3)
    examples_updated: int | None = Field(default=None, strict=True, ge=0, le=3)
    examples_unchanged: int | None = Field(default=None, strict=True, ge=0, le=3)
    verified_example_count: Literal[3] | None = None

    @model_validator(mode="after")
    def require_closed_success_shape(self) -> "Task4DatasetCommandResult":
        operational = (
            self.dataset_id,
            self.dataset_created,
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


def _exit_code(status: Task4DatasetCommandStatus) -> Literal[0, 2, 3, 4]:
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
        "verification_failed",
    }:
        return 3
    return 4


def _failure(status: Task4DatasetCommandStatus) -> Task4DatasetCommandResult:
    return Task4DatasetCommandResult(status=status, exit_code=_exit_code(status))


def _success(receipt: Task4DatasetSyncReceipt) -> Task4DatasetCommandResult:
    return Task4DatasetCommandResult(
        status="synchronized",
        exit_code=0,
        dataset_id=receipt.dataset_id,
        dataset_created=receipt.dataset_created,
        examples_created=receipt.examples_created,
        examples_updated=receipt.examples_updated,
        examples_unchanged=receipt.examples_unchanged,
        verified_example_count=receipt.verified_example_count,
    )


def run_task4_pilot_dataset_sync(
    environ: Mapping[str, str] | None = None,
) -> Task4DatasetCommandResult:
    """Load, synchronize, and return one closed Task 4 result."""

    try:
        manifest = load_task4_pilot_manifest()
    except Task4PilotDatasetError:
        return _failure("manifest_invalid")

    try:
        settings = load_langsmith_eval_settings(environ)
    except LangSmithEvalConfigurationError as exc:
        return _failure(exc.code)

    try:
        receipt = synchronize_task4_pilot_dataset(
            settings=settings,
            manifest=manifest,
        )
    except Task4DatasetSyncError as exc:
        return _failure(exc.code)
    return _success(receipt)


def main(argv: Sequence[str] | None = None) -> int:
    """Print one sanitized JSON object; Task 4 accepts no command arguments."""

    args = tuple(sys.argv[1:] if argv is None else argv)
    if args:
        result = _failure("configuration_invalid")
    else:
        result = run_task4_pilot_dataset_sync()
    print(result.model_dump_json(exclude_none=True))
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "Task4DatasetCommandResult",
    "main",
    "run_task4_pilot_dataset_sync",
]
