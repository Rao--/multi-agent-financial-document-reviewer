"""Publish the clean 40-case release candidate as a new LangSmith lineage.

The Task 9 experiment remains immutable historical evidence.  This module owns
a distinct experiment name and UUID namespaces, and refuses cloud activity
unless the complete local golden run passes all six evaluators with zero false
releases.
"""

from __future__ import annotations

from typing import Final, Literal
from uuid import UUID

from financial_reviewer.evals.golden_target import Task6GoldenRunResult
from financial_reviewer.evals.langsmith_golden_experiment import (
    GoldenExperimentReceipt,
    GoldenExperimentSpec,
    TASK9_EXPERIMENT_NAME,
    Task9GoldenExperimentError,
    publish_golden_experiment,
)
from financial_reviewer.evals.langsmith_runtime import LangSmithEvalSettings


RELEASE_CANDIDATE_EXPERIMENT_NAME: Final[str] = "week4-release-candidate-v1"
RELEASE_CANDIDATE_EXPERIMENT_DESCRIPTION: Final[str] = (
    "Forty-case deterministic release candidate after identity, outcome, and "
    "tool-budget corrections."
)
RELEASE_CANDIDATE_CONTRACT_VERSION: Final[str] = "week4-release-candidate-v1"
RELEASE_CANDIDATE_IMPLEMENTATION_VERSION: Final[str] = (
    "financial-reviewer-release-candidate-v1"
)
RELEASE_CANDIDATE_EXPECTED_CASE_COUNT: Final[int] = 40
RELEASE_CANDIDATE_EXPECTED_SPAN_COUNT: Final[int] = 1784

# These namespaces are permanent identifiers for this release-candidate
# lineage and intentionally differ from both Task 5 and Task 9.
_RELEASE_RUN_NAMESPACE: Final[UUID] = UUID(
    "3b495736-d4f3-4213-b4ed-a746da753bd2"
)
_RELEASE_FEEDBACK_NAMESPACE: Final[UUID] = UUID(
    "65c09b76-8e3b-4b1c-930a-a922243a79c0"
)
_RELEASE_SPEC = GoldenExperimentSpec(
    experiment_name=RELEASE_CANDIDATE_EXPERIMENT_NAME,
    description=RELEASE_CANDIDATE_EXPERIMENT_DESCRIPTION,
    contract_version=RELEASE_CANDIDATE_CONTRACT_VERSION,
    implementation_version=RELEASE_CANDIDATE_IMPLEMENTATION_VERSION,
    baseline_experiment_name=TASK9_EXPERIMENT_NAME,
    expected_span_count=RELEASE_CANDIDATE_EXPECTED_SPAN_COUNT,
    run_namespace=_RELEASE_RUN_NAMESPACE,
    feedback_namespace=_RELEASE_FEEDBACK_NAMESPACE,
    require_clean_run=True,
    require_exact_wire_readback=True,
)


class ReleaseCandidateExperimentReceipt(GoldenExperimentReceipt):
    """Closed receipt proving the release-candidate acceptance contract."""

    status: Literal["completed"] = "completed"
    experiment_name: Literal["week4-release-candidate-v1"] = (
        RELEASE_CANDIDATE_EXPERIMENT_NAME
    )
    evaluated_case_count: Literal[40] = RELEASE_CANDIDATE_EXPECTED_CASE_COUNT
    uploaded_span_count: Literal[1784] = RELEASE_CANDIDATE_EXPECTED_SPAN_COUNT
    verified_span_count: Literal[1784] = RELEASE_CANDIDATE_EXPECTED_SPAN_COUNT
    quality_finding_count: Literal[0] = 0
    false_release_count: Literal[0] = 0


ReleaseCandidateExperimentError = Task9GoldenExperimentError


def run_release_candidate_experiment(
    *,
    settings: LangSmithEvalSettings,
    golden_run: Task6GoldenRunResult,
) -> ReleaseCandidateExperimentReceipt:
    """Publish only a locally clean 40-case run into the new experiment."""

    receipt = publish_golden_experiment(
        settings=settings,
        golden_run=golden_run,
        spec=_RELEASE_SPEC,
    )
    return ReleaseCandidateExperimentReceipt.model_validate(
        receipt.model_dump(mode="python", warnings="none")
    )


__all__ = [
    "RELEASE_CANDIDATE_CONTRACT_VERSION",
    "RELEASE_CANDIDATE_EXPECTED_CASE_COUNT",
    "RELEASE_CANDIDATE_EXPECTED_SPAN_COUNT",
    "RELEASE_CANDIDATE_EXPERIMENT_DESCRIPTION",
    "RELEASE_CANDIDATE_EXPERIMENT_NAME",
    "RELEASE_CANDIDATE_IMPLEMENTATION_VERSION",
    "ReleaseCandidateExperimentError",
    "ReleaseCandidateExperimentReceipt",
    "run_release_candidate_experiment",
]
