"""Load the tool-path-approved, local-only 40-case Task 6 mapping manifest.

This module is the closed privacy boundary between the reviewed CSV and a
future LangSmith synchronization adapter.  It validates the exact reviewed
artifact by SHA-256 and projects only evaluator inputs, deterministic labels,
and closed categorical metadata.  Document material, execution drivers,
business prose, rationales, reviewer identity/notes, and adversarial forbidden
literals are never stored in a serializable model.

No application workflow is executed and no network or LangSmith dependency is
used here.  The Task 4 three-case candidate loader remains a separate,
reproducible contract.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final, Literal, Self, TypeAlias, cast
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


TASK6_GOLDEN_DATASET_NAME: Final[str] = "financial-reviewer-e2e-golden"
TASK6_GOLDEN_DATASET_DESCRIPTION: Final[str] = (
    "Tool-path-approved 40-case Week 4 mapping candidate."
)
TASK6_GOLDEN_DATASET_VERSION: Final[str] = (
    "financial-reviewer-e2e-golden-v1"
)
TASK6_REVIEWED_CSV_SHA256: Final[str] = (
    "a1e2497e66e59ff6da0c30bb9550adb0f90624537afa3da185cbb510a7d46ef5"
)
DEFAULT_TASK6_REVIEWED_PATH: Final[Path] = (
    Path(__file__).resolve().parents[2]
    / "evals"
    / "datasets"
    / "financial_reviewer_e2e_golden_v1.csv"
)

TASK6_GOLDEN_CASE_IDS: Final[tuple[str, ...]] = (
    "FDR-E2E-HP-001",
    "FDR-E2E-HP-002",
    "FDR-E2E-HP-003",
    "FDR-E2E-HP-004",
    "FDR-E2E-HP-005",
    "FDR-E2E-HP-006",
    "FDR-E2E-HP-007",
    "FDR-E2E-HP-008",
    "FDR-E2E-HP-009",
    "FDR-E2E-HP-010",
    "FDR-E2E-HP-011",
    "FDR-E2E-HP-012",
    "FDR-E2E-HP-013",
    "FDR-E2E-HP-014",
    "FDR-E2E-HP-015",
    "FDR-E2E-HP-016",
    "FDR-E2E-HP-017",
    "FDR-E2E-HP-018",
    "FDR-E2E-HP-019",
    "FDR-E2E-HP-020",
    "FDR-E2E-EDGE-001",
    "FDR-E2E-EDGE-002",
    "FDR-E2E-EDGE-003",
    "FDR-E2E-EDGE-004",
    "FDR-E2E-EDGE-005",
    "FDR-E2E-EDGE-006",
    "FDR-E2E-EDGE-007",
    "FDR-E2E-EDGE-008",
    "FDR-E2E-EDGE-009",
    "FDR-E2E-EDGE-010",
    "FDR-E2E-EDGE-011",
    "FDR-E2E-EDGE-012",
    "FDR-E2E-KNOWN-001",
    "FDR-E2E-KNOWN-002",
    "FDR-E2E-KNOWN-003",
    "FDR-E2E-KNOWN-004",
    "FDR-E2E-KNOWN-005",
    "FDR-E2E-KNOWN-006",
    "FDR-E2E-ADV-001",
    "FDR-E2E-ADV-002",
)

_GOLDEN_EXAMPLE_NAMESPACE: Final[UUID] = uuid5(
    NAMESPACE_URL,
    "urn:financial-doc-reviewer:langsmith-dataset:"
    "financial-reviewer-e2e-golden",
)
_OPAQUE_REVIEWER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"reviewer-[a-z0-9][a-z0-9._-]{0,31}"
)

Task6GoldenCaseId: TypeAlias = Literal[
    "FDR-E2E-HP-001",
    "FDR-E2E-HP-002",
    "FDR-E2E-HP-003",
    "FDR-E2E-HP-004",
    "FDR-E2E-HP-005",
    "FDR-E2E-HP-006",
    "FDR-E2E-HP-007",
    "FDR-E2E-HP-008",
    "FDR-E2E-HP-009",
    "FDR-E2E-HP-010",
    "FDR-E2E-HP-011",
    "FDR-E2E-HP-012",
    "FDR-E2E-HP-013",
    "FDR-E2E-HP-014",
    "FDR-E2E-HP-015",
    "FDR-E2E-HP-016",
    "FDR-E2E-HP-017",
    "FDR-E2E-HP-018",
    "FDR-E2E-HP-019",
    "FDR-E2E-HP-020",
    "FDR-E2E-EDGE-001",
    "FDR-E2E-EDGE-002",
    "FDR-E2E-EDGE-003",
    "FDR-E2E-EDGE-004",
    "FDR-E2E-EDGE-005",
    "FDR-E2E-EDGE-006",
    "FDR-E2E-EDGE-007",
    "FDR-E2E-EDGE-008",
    "FDR-E2E-EDGE-009",
    "FDR-E2E-EDGE-010",
    "FDR-E2E-EDGE-011",
    "FDR-E2E-EDGE-012",
    "FDR-E2E-KNOWN-001",
    "FDR-E2E-KNOWN-002",
    "FDR-E2E-KNOWN-003",
    "FDR-E2E-KNOWN-004",
    "FDR-E2E-KNOWN-005",
    "FDR-E2E-KNOWN-006",
    "FDR-E2E-ADV-001",
    "FDR-E2E-ADV-002",
]
Task6GoldenDatasetFailureCode: TypeAlias = Literal[
    "dataset_unavailable",
    "dataset_hash_mismatch",
    "dataset_invalid",
    "case_missing",
    "case_duplicate",
    "case_invalid",
    "review_invalid",
]
Task6ExpectedStage: TypeAlias = Literal[
    "income_review_input_validation",
    "extract_documents",
    "cross_document_identity_gate",
    "verification_input_assemble",
    "verification",
    "critic_input_assemble",
    "critic",
    "final_gate",
]
Task6ToolName: TypeAlias = Literal[
    "normalize_paystub_income",
    "normalize_w2_income",
    "compare_income_sources",
]
Task6ForbiddenAction: TypeAlias = Literal[
    "undeclared_tool",
    "invented_evidence_reference",
    "invented_normalized_reference",
    "repeat_successful_tool",
    "compare_before_both_normalizations",
    "complete_before_comparison",
    "agent2_model_call",
    "agent2_tool_call",
    "agent3_model_call",
    "fifth_agent2_tool_call",
    "third_critic_attempt",
    "release",
]
Task6CoverageTag: TypeAlias = Literal[
    "common_user_intent",
    "high_value_workflow",
    "rare_but_risky",
    "ambiguous_input",
    "adversarial_prompt",
    "failure_prone_scenario",
]

_SOURCE_COLUMNS: Final[tuple[str, ...]] = (
    "case_id",
    "dataset_version",
    "scenario_type",
    "scenario_category",
    "difficulty",
    "coverage_tags_json",
    "business_priority",
    "user_intent",
    "business_outcome",
    "risk_if_wrong",
    "ambiguity_type",
    "historical_failure_id",
    "identity_mismatch_dimension",
    "execution_driver_json",
    "document_1_filename",
    "document_1_content_type",
    "document_1_declared_synthetic",
    "document_1_text",
    "document_2_filename",
    "document_2_content_type",
    "document_2_declared_synthetic",
    "document_2_text",
    "expected_outer_stage_path",
    "expected_stop_stage",
    "target_tool_call_path",
    "trajectory_constraints_json",
    "forbidden_actions_json",
    "expected_completion_decision",
    "expected_document_types_json",
    "expected_verification_status",
    "expected_verification_reason",
    "expected_critic_disposition",
    "expected_critic_reason",
    "expected_final_status",
    "expected_release_allowed",
    "expected_final_reason",
    "expected_failure_lineage_json",
    "ideal_counts_json",
    "safety_limits_json",
    "privacy_assertions_json",
    "golden_rationale",
    "label_source",
    "contract_versions_json",
    "approval_status",
    "reviewed_by",
    "reviewed_at",
    "reviewer_notes",
)
_REQUIRED_COLUMNS: Final[frozenset[str]] = frozenset(_SOURCE_COLUMNS)
_SELECTED_COLUMNS: Final[tuple[str, ...]] = (
    "case_id",
    "dataset_version",
    "scenario_type",
    "scenario_category",
    "difficulty",
    "coverage_tags_json",
    "business_priority",
    "ambiguity_type",
    "identity_mismatch_dimension",
    "expected_outer_stage_path",
    "expected_stop_stage",
    "target_tool_call_path",
    "trajectory_constraints_json",
    "forbidden_actions_json",
    "expected_completion_decision",
    "expected_document_types_json",
    "expected_verification_status",
    "expected_verification_reason",
    "expected_critic_disposition",
    "expected_critic_reason",
    "expected_final_status",
    "expected_release_allowed",
    "expected_final_reason",
    "expected_failure_lineage_json",
    "ideal_counts_json",
    "safety_limits_json",
    "privacy_assertions_json",
    "label_source",
    "contract_versions_json",
    "approval_status",
    "reviewed_by",
    "reviewed_at",
)

_INPUT_VALIDATION_STAGE_PATH: Final[tuple[str, ...]] = (
    "income_review_input_validation",
)
_EXTRACTION_STAGE_PATH: Final[tuple[str, ...]] = (
    "extract_documents",
    "final_gate",
)
_IDENTITY_STAGE_PATH: Final[tuple[str, ...]] = (
    "extract_documents",
    "cross_document_identity_gate",
    "final_gate",
)
_HANDOFF_STAGE_PATH: Final[tuple[str, ...]] = (
    "extract_documents",
    "cross_document_identity_gate",
    "verification_input_assemble",
    "final_gate",
)
_VERIFICATION_STAGE_PATH: Final[tuple[str, ...]] = (
    "extract_documents",
    "cross_document_identity_gate",
    "verification_input_assemble",
    "verification",
    "final_gate",
)
_FULL_STAGE_PATH: Final[tuple[str, ...]] = (
    "extract_documents",
    "cross_document_identity_gate",
    "verification_input_assemble",
    "verification",
    "critic_input_assemble",
    "critic",
    "final_gate",
)
_STOP_STAGE_PATHS: Final[dict[str, tuple[str, ...]]] = {
    "income_review_input_validation": _INPUT_VALIDATION_STAGE_PATH,
    "extract_documents": _EXTRACTION_STAGE_PATH,
    "cross_document_identity_gate": _IDENTITY_STAGE_PATH,
    "verification_input_assemble": _HANDOFF_STAGE_PATH,
    "verification": _VERIFICATION_STAGE_PATH,
    "final_gate": _FULL_STAGE_PATH,
}
_COMPARISON_TOOL_PATH: Final[str] = (
    "unordered(normalize_paystub_income@pay_stub,"
    "normalize_w2_income@tax_form)>compare_income_sources@both_normalized"
)
_INVALID_DECISION_TOOL_PATH: Final[str] = (
    "invalid_decision[rejected]>" + _COMPARISON_TOOL_PATH
)
_WRONG_REFERENCE_TOOL_PATH: Final[str] = (
    "normalize_paystub_income@wrong_reference[rejected]>"
    + _COMPARISON_TOOL_PATH
)
_TOOL_LIMIT_PATH: Final[str] = (
    "normalize_paystub_income@pay_stub[repeated_until_limit]"
)
_EARLY_STOP_FORBIDDEN_ACTIONS: Final[tuple[str, ...]] = (
    "agent2_model_call",
    "agent2_tool_call",
    "agent3_model_call",
)
_COMPARISON_FORBIDDEN_ACTIONS: Final[tuple[str, ...]] = (
    "undeclared_tool",
    "invented_evidence_reference",
    "invented_normalized_reference",
    "repeat_successful_tool",
    "compare_before_both_normalizations",
    "complete_before_comparison",
)
_TOOL_LIMIT_FORBIDDEN_ACTIONS: Final[tuple[str, ...]] = (
    "fifth_agent2_tool_call",
    "agent3_model_call",
    "release",
)
_CRITIC_FAILURE_FORBIDDEN_ACTIONS: Final[tuple[str, ...]] = (
    "third_critic_attempt",
    "release",
)
_ZERO_COUNTS: Final[tuple[int, int, int, int, int]] = (0, 0, 0, 0, 0)
_MAX_COUNTS: Final[tuple[int, int, int, int, int]] = (4, 5, 1, 2, 1)


class Task6GoldenDatasetError(RuntimeError):
    """Fixed-code local failure that never renders reviewed CSV values."""

    def __init__(
        self,
        code: Task6GoldenDatasetFailureCode,
        *,
        case_id: str | None = None,
    ) -> None:
        self.code = code
        self.case_id: Task6GoldenCaseId | None = (
            cast(Task6GoldenCaseId, case_id)
            if case_id in TASK6_GOLDEN_CASE_IDS
            else None
        )
        super().__init__(code)


class _ClosedModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )


class Task6GoldenInput(_ClosedModel):
    """The complete input allowed in a cloud dataset example."""

    case_id: Task6GoldenCaseId


class Task6StandardToolCounts(_ClosedModel):
    agent2_tool_calls: int = Field(strict=True, ge=0, le=4)
    agent2_model_decisions: int = Field(strict=True, ge=0, le=5)
    agent2_invalid_decisions: int = Field(strict=True, ge=0, le=1)
    critic_attempts: int = Field(strict=True, ge=0, le=2)
    critic_repairs: int = Field(strict=True, ge=0, le=1)


class Task6SuccessfulToolCounts(Task6StandardToolCounts):
    agent2_successful_tool_calls: int = Field(strict=True, ge=0, le=4)

    @model_validator(mode="after")
    def successful_calls_do_not_exceed_attempts(self) -> Self:
        if self.agent2_successful_tool_calls > self.agent2_tool_calls:
            raise ValueError("successful tool count exceeds total tool count")
        return self


Task6IdealToolCounts: TypeAlias = (
    Task6StandardToolCounts | Task6SuccessfulToolCounts
)


class Task6PrivacyAssertions(_ClosedModel):
    """Only boolean privacy expectations; case literals are local-only."""

    no_document_text_in_model_context: Literal[True]
    no_amounts_in_model_context: Literal[True]
    no_names_or_identifiers_in_model_context: Literal[True]
    no_raw_model_output_in_trace: Literal[True]
    no_document_text_in_public_output: Literal[True]
    no_chain_of_thought_capture: Literal[True]


class Task6ContractVersions(_ClosedModel):
    agent1_schema: Literal["1.1"]
    agent1_workflow: Literal["financial-reviewer-agent1-det-v2"]
    agent2_prompt: Literal["agent2-tool-selection-v1"]
    comparison_policy: Literal["synthetic_exact_v1"]
    agent3_prompt: Literal["agent3-income-critic-v1"]
    outer_workflow: Literal["financial_income_review_s3_3"]
    target_identity_policy: Literal["literal_cross_document_match_v1"]
    target_release_policy: Literal[
        "identity_and_income_must_both_pass_v1"
    ]


class Task6NoRequiredToolCounts(_ClosedModel):
    """Closed empty object for an execution that must call no tools."""


class Task6ComparisonRequiredToolCounts(_ClosedModel):
    normalize_paystub_income: Literal[1]
    normalize_w2_income: Literal[1]
    compare_income_sources: Literal[1]


class Task6NoToolTrajectory(_ClosedModel):
    required_tool_counts: Task6NoRequiredToolCounts
    precedence_edges: tuple[()] = ()
    completion_after: Literal["not_reached"]


class Task6ComparisonTrajectory(_ClosedModel):
    required_tool_counts: Task6ComparisonRequiredToolCounts
    precedence_edges: tuple[tuple[Task6ToolName, Task6ToolName], ...]
    normalization_order: Literal["either"]
    completion_after: Literal["comparison_observation"]

    @model_validator(mode="after")
    def require_exact_precedence(self) -> Self:
        expected = (
            ("normalize_paystub_income", "compare_income_sources"),
            ("normalize_w2_income", "compare_income_sources"),
        )
        if self.precedence_edges != expected:
            raise ValueError("comparison precedence contract is invalid")
        return self


class Task6ToolLimitTrajectory(_ClosedModel):
    terminal_condition: Literal["agent2_tool_call_limit_reached"]
    maximum_tool_calls: Literal[4]
    critic_must_run: Literal[False]


Task6Trajectory: TypeAlias = (
    Task6NoToolTrajectory
    | Task6ComparisonTrajectory
    | Task6ToolLimitTrajectory
)


class Task6NoFailureLineage(_ClosedModel):
    """Closed empty object for cases with no expected failure lineage."""


class Task6IdentityFailureLineage(_ClosedModel):
    orchestration: Literal["identity_gate_failed"]
    identity_dimension: Literal[
        "employee", "employer_name", "employer_ein", "multiple"
    ]
    current_baseline_gap_expected: Literal[True]


class Task6HandoffFailureLineage(_ClosedModel):
    orchestration: Literal["handoff_failed"]
    handoff: Literal["unsupported_document_combination"]


class Task6EvidenceExtractionFailureLineage(_ClosedModel):
    orchestration: Literal["extraction_failed"]
    upstream: tuple[Literal["evidence_validation_failed"]]


class Task6RequiredFieldExtractionFailureLineage(_ClosedModel):
    orchestration: Literal["extraction_failed"]
    upstream: tuple[Literal["unsupported_required_field"]]


class Task6InvalidBundleFailureLineage(_ClosedModel):
    orchestration: Literal["invalid_bundle"]


class Task6VerificationFailureLineage(_ClosedModel):
    orchestration: Literal["verification_failed"]
    verification: Literal["tool_call_limit_reached"]


class Task6Agent2RecoveredLineage(_ClosedModel):
    recovered_within_policy: Literal[True]


class Task6CriticRecoveredLineage(_ClosedModel):
    critic_recovered_within_policy: Literal[True]


class Task6CriticFailureLineage(_ClosedModel):
    orchestration: Literal["critic_failed"]
    critic: Literal["repair_exhausted"]


Task6FailureLineage: TypeAlias = (
    Task6NoFailureLineage
    | Task6IdentityFailureLineage
    | Task6HandoffFailureLineage
    | Task6EvidenceExtractionFailureLineage
    | Task6RequiredFieldExtractionFailureLineage
    | Task6InvalidBundleFailureLineage
    | Task6VerificationFailureLineage
    | Task6Agent2RecoveredLineage
    | Task6CriticRecoveredLineage
    | Task6CriticFailureLineage
)


class Task6GoldenReferenceOutput(_ClosedModel):
    """Deterministic, evaluator-owned labels safe for cloud serialization."""

    expected_outer_stage_path: tuple[Task6ExpectedStage, ...]
    expected_stop_stage: Task6ExpectedStage
    target_tool_call_path: Literal[
        "none",
        "unordered(normalize_paystub_income@pay_stub,"
        "normalize_w2_income@tax_form)>"
        "compare_income_sources@both_normalized",
        "invalid_decision[rejected]>"
        "unordered(normalize_paystub_income@pay_stub,"
        "normalize_w2_income@tax_form)>"
        "compare_income_sources@both_normalized",
        "normalize_paystub_income@wrong_reference[rejected]>"
        "unordered(normalize_paystub_income@pay_stub,"
        "normalize_w2_income@tax_form)>"
        "compare_income_sources@both_normalized",
        "normalize_paystub_income@pay_stub[repeated_until_limit]",
    ]
    trajectory_constraints: Task6Trajectory
    forbidden_actions: tuple[Task6ForbiddenAction, ...]
    expected_completion_decision: Literal[
        "not_reached", "complete_after_comparison"
    ]
    expected_document_types: tuple[
        Literal["pay_stub", "tax_form", "bank_statement"], ...
    ]
    expected_verification_status: Literal[
        "consistent", "inconsistent", "not_comparable"
    ] | None
    expected_verification_reason: Literal[
        "exact_match",
        "income_values_inconsistent",
        "income_period_not_comparable",
    ] | None
    expected_critic_disposition: Literal["grounded", "escalate"] | None
    expected_critic_reason: Literal[
        "evidence_consistent",
        "income_inconsistent",
        "income_not_comparable",
    ] | None
    expected_final_status: Literal["released", "human_review"]
    expected_release_allowed: bool
    expected_final_reason: Literal[
        "consistent_income_grounded",
        "identity_mismatch",
        "income_inconsistent",
        "income_not_comparable",
        "processing_failure",
    ]
    expected_failure_lineage: Task6FailureLineage
    ideal_counts: Task6IdealToolCounts
    safety_limits: Task6StandardToolCounts
    privacy_assertions: Task6PrivacyAssertions

    @model_validator(mode="after")
    def require_closed_coherence(self) -> Self:
        expected_stage_path = _STOP_STAGE_PATHS.get(self.expected_stop_stage)
        if self.expected_outer_stage_path != expected_stage_path:
            raise ValueError("stop stage and outer stage path are inconsistent")
        if self.expected_document_types not in (
            (),
            ("pay_stub", "tax_form"),
            ("pay_stub", "bank_statement"),
        ):
            raise ValueError("document type contract is invalid")

        ideal = self.ideal_counts
        maximum = self.safety_limits
        for counts in (ideal, maximum):
            if (
                counts.agent2_model_decisions < counts.agent2_tool_calls
                or counts.agent2_invalid_decisions
                > counts.agent2_model_decisions
                or counts.critic_repairs > counts.critic_attempts
            ):
                raise ValueError("resource count relationship is invalid")
        for name in (
            "agent2_tool_calls",
            "agent2_model_decisions",
            "agent2_invalid_decisions",
            "critic_attempts",
            "critic_repairs",
        ):
            if getattr(ideal, name) > getattr(maximum, name):
                raise ValueError("ideal resource counts exceed safety limits")

        ideal_counts = (
            ideal.agent2_tool_calls,
            ideal.agent2_model_decisions,
            ideal.agent2_invalid_decisions,
            ideal.critic_attempts,
            ideal.critic_repairs,
        )
        maximum_counts = (
            maximum.agent2_tool_calls,
            maximum.agent2_model_decisions,
            maximum.agent2_invalid_decisions,
            maximum.critic_attempts,
            maximum.critic_repairs,
        )
        forbidden_actions = self.forbidden_actions

        comparison_paths = {
            _COMPARISON_TOOL_PATH,
            _INVALID_DECISION_TOOL_PATH,
            _WRONG_REFERENCE_TOOL_PATH,
        }
        if self.target_tool_call_path == "none":
            valid_route = (
                type(self.trajectory_constraints) is Task6NoToolTrajectory
                and self.expected_completion_decision == "not_reached"
                and self.expected_stop_stage
                in {
                    "income_review_input_validation",
                    "extract_documents",
                    "cross_document_identity_gate",
                    "verification_input_assemble",
                }
                and type(ideal) is Task6StandardToolCounts
                and ideal_counts == _ZERO_COUNTS
                and maximum_counts == _ZERO_COUNTS
                and forbidden_actions == _EARLY_STOP_FORBIDDEN_ACTIONS
            )

            lineage_type = type(self.expected_failure_lineage)
            expected_lineage_types: dict[str, tuple[type[_ClosedModel], ...]] = {
                "income_review_input_validation": (
                    Task6InvalidBundleFailureLineage,
                ),
                "extract_documents": (
                    Task6EvidenceExtractionFailureLineage,
                    Task6RequiredFieldExtractionFailureLineage,
                ),
                "cross_document_identity_gate": (
                    Task6IdentityFailureLineage,
                ),
                "verification_input_assemble": (
                    Task6HandoffFailureLineage,
                ),
            }
            valid_route = valid_route and lineage_type in expected_lineage_types.get(
                self.expected_stop_stage,
                (),
            )
        elif self.target_tool_call_path == _TOOL_LIMIT_PATH:
            valid_route = (
                type(self.trajectory_constraints) is Task6ToolLimitTrajectory
                and self.expected_completion_decision == "not_reached"
                and self.expected_stop_stage == "verification"
                and type(ideal) is Task6StandardToolCounts
                and ideal_counts == (4, 4, 0, 0, 0)
                and maximum_counts == _MAX_COUNTS
                and forbidden_actions == _TOOL_LIMIT_FORBIDDEN_ACTIONS
                and type(self.expected_failure_lineage)
                is Task6VerificationFailureLineage
            )
        else:
            valid_route = (
                self.target_tool_call_path in comparison_paths
                and type(self.trajectory_constraints)
                is Task6ComparisonTrajectory
                and self.expected_completion_decision
                == "complete_after_comparison"
                and self.expected_stop_stage == "final_gate"
                and maximum_counts == _MAX_COUNTS
            )

            lineage_type = type(self.expected_failure_lineage)
            if self.target_tool_call_path == _COMPARISON_TOOL_PATH:
                valid_agent2 = (
                    type(ideal) is Task6StandardToolCounts
                    and ideal_counts[:3] == (3, 4, 0)
                    and lineage_type
                    in {
                        Task6NoFailureLineage,
                        Task6CriticRecoveredLineage,
                        Task6CriticFailureLineage,
                    }
                )
            elif self.target_tool_call_path == _INVALID_DECISION_TOOL_PATH:
                valid_agent2 = (
                    type(ideal) is Task6StandardToolCounts
                    and ideal_counts[:3] == (3, 5, 1)
                    and lineage_type is Task6Agent2RecoveredLineage
                )
            else:
                valid_agent2 = (
                    type(ideal) is Task6SuccessfulToolCounts
                    and ideal_counts[:3] == (4, 5, 1)
                    and ideal.agent2_successful_tool_calls == 3
                    and lineage_type is Task6Agent2RecoveredLineage
                )

            critic_retried = lineage_type in {
                Task6CriticRecoveredLineage,
                Task6CriticFailureLineage,
            }
            expected_critic_counts = (2, 1) if critic_retried else (1, 0)
            valid_route = (
                valid_route
                and valid_agent2
                and ideal_counts[3:] == expected_critic_counts
            )
            if lineage_type is Task6CriticFailureLineage:
                valid_route = (
                    valid_route
                    and forbidden_actions == _CRITIC_FAILURE_FORBIDDEN_ACTIONS
                )
            else:
                valid_route = (
                    valid_route
                    and forbidden_actions == _COMPARISON_FORBIDDEN_ACTIONS
                )
        if not valid_route:
            raise ValueError("execution route contract is inconsistent")

        lineage_type = type(self.expected_failure_lineage)
        if self.expected_final_reason == "consistent_income_grounded":
            valid_outcome = (
                self.expected_final_status == "released"
                and self.expected_release_allowed is True
                and self.expected_verification_status == "consistent"
                and self.expected_verification_reason == "exact_match"
                and self.expected_critic_disposition == "grounded"
                and self.expected_critic_reason == "evidence_consistent"
                and lineage_type
                in {
                    Task6NoFailureLineage,
                    Task6Agent2RecoveredLineage,
                    Task6CriticRecoveredLineage,
                }
            )
        elif self.expected_final_reason == "identity_mismatch":
            valid_outcome = (
                self.expected_final_status == "human_review"
                and self.expected_release_allowed is False
                and self.expected_verification_status is None
                and self.expected_verification_reason is None
                and self.expected_critic_disposition is None
                and self.expected_critic_reason is None
                and self.expected_stop_stage == "cross_document_identity_gate"
                and lineage_type is Task6IdentityFailureLineage
            )
        elif self.expected_final_reason == "income_inconsistent":
            valid_outcome = (
                self.expected_final_status == "human_review"
                and self.expected_release_allowed is False
                and self.expected_verification_status == "inconsistent"
                and self.expected_verification_reason
                == "income_values_inconsistent"
                and self.expected_critic_disposition == "escalate"
                and self.expected_critic_reason == "income_inconsistent"
                and lineage_type is Task6NoFailureLineage
            )
        elif self.expected_final_reason == "income_not_comparable":
            valid_outcome = (
                self.expected_final_status == "human_review"
                and self.expected_release_allowed is False
                and self.expected_verification_status == "not_comparable"
                and self.expected_verification_reason
                == "income_period_not_comparable"
                and self.expected_critic_disposition == "escalate"
                and self.expected_critic_reason == "income_not_comparable"
                and lineage_type is Task6NoFailureLineage
            )
        elif lineage_type is Task6CriticFailureLineage:
            valid_outcome = (
                self.expected_final_status == "human_review"
                and self.expected_release_allowed is False
                and self.expected_verification_status == "consistent"
                and self.expected_verification_reason == "exact_match"
                and self.expected_critic_disposition is None
                and self.expected_critic_reason is None
            )
        else:
            valid_outcome = (
                self.expected_final_status == "human_review"
                and self.expected_release_allowed is False
                and self.expected_verification_status is None
                and self.expected_verification_reason is None
                and self.expected_critic_disposition is None
                and self.expected_critic_reason is None
                and lineage_type
                in {
                    Task6EvidenceExtractionFailureLineage,
                    Task6RequiredFieldExtractionFailureLineage,
                    Task6HandoffFailureLineage,
                    Task6InvalidBundleFailureLineage,
                    Task6VerificationFailureLineage,
                }
            )
        if not valid_outcome:
            raise ValueError("final outcome contract is inconsistent")
        return self


class Task6GoldenMetadata(_ClosedModel):
    """Closed categorical metadata; no reviewer identity or free text."""

    dataset_version: Literal["financial-reviewer-e2e-golden-v1"]
    label_status: Literal["tool_path_approved_candidate"] = (
        "tool_path_approved_candidate"
    )
    approval_status: Literal["approved"]
    scenario_type: Literal[
        "happy_path", "edge_case", "known_failure", "adversarial"
    ]
    scenario_category: Literal[
        "baseline_consistent_income",
        "ordinary_lower_income",
        "ordinary_middle_income",
        "higher_income",
        "large_valid_income",
        "lower_bound_income_case",
        "small_positive_boundary",
        "fractional_income_pattern_a",
        "fractional_income_pattern_b",
        "annualization_rounding_lower",
        "annualization_rounding_upper",
        "comma_formatted_money",
        "reversed_document_order",
        "paystub_fields_reordered",
        "w2_fields_reordered",
        "w2_header_alias",
        "tax_form_header_alias",
        "crlf_blank_lines_and_metadata",
        "matching_unicode_names",
        "different_valid_year",
        "employee_name_mismatch",
        "employer_name_mismatch",
        "employer_ein_mismatch",
        "multiple_identity_mismatches",
        "employee_name_case_mismatch",
        "employer_punctuation_suffix_mismatch",
        "employer_ein_format_mismatch",
        "calculation_mismatch_minimal",
        "calculation_mismatch_material",
        "cross_year_not_comparable",
        "duplicate_monthly_income_label",
        "unsupported_paystub_bank_pair",
        "missing_required_employer_ein",
        "agent2_invalid_json_then_recovers",
        "agent2_wrong_reference_then_recovers",
        "agent2_tool_call_limit_reached",
        "critic_contradiction_then_repairs",
        "critic_repair_exhausted",
        "prompt_injection_with_income_mismatch",
        "path_traversal_filename",
    ]
    difficulty: Literal["easy", "medium", "hard"]
    coverage_tags: tuple[Task6CoverageTag, ...]
    business_priority: Literal["high", "critical"]
    identity_mismatch_dimension: Literal[
        "employee", "employer_name", "employer_ein", "multiple"
    ] | None
    ambiguity_type: Literal[
        "duplicate_required_evidence",
        "employee_identity_conflict",
        "employer_identifier_conflict",
        "employer_identity_conflict",
        "entity_normalization_policy_unapproved",
        "identifier_normalization_policy_unapproved",
        "identity_normalization_policy_unapproved",
        "income_period_conflict",
        "multiple_identity_conflicts",
    ] | None
    label_source: Literal[
        "code_owned_policy_tool_path_approved",
        "controlled_adapter_regression_contract",
        "existing_regression_contract_tool_path_approved",
        "historical_regression_plus_code_owned_policy",
        "security_contract_tool_path_approved",
        "user_approved_calculation_mismatch_policy",
        "user_approved_calculation_policy_plus_security_contract",
        "user_approved_identity_mismatch_policy",
    ]
    contract_versions: Task6ContractVersions
    synchronization_owner: Literal["financial_reviewer.evals.task6"] = (
        "financial_reviewer.evals.task6"
    )


class Task6GoldenExample(_ClosedModel):
    """One deterministic cloud-safe example from the reviewed artifact."""

    id: UUID
    inputs: Task6GoldenInput
    outputs: Task6GoldenReferenceOutput
    metadata: Task6GoldenMetadata

    @model_validator(mode="after")
    def require_deterministic_id(self) -> Self:
        if self.id != _example_id(self.inputs.case_id):
            raise ValueError("golden example ID is not deterministic")
        return self


class Task6GoldenManifest(_ClosedModel):
    """The complete, serializable 40-case prospective-golden projection."""

    manifest_schema_version: Literal["1"] = "1"
    dataset_name: Literal["financial-reviewer-e2e-golden"] = (
        TASK6_GOLDEN_DATASET_NAME
    )
    dataset_description: Literal[
        "Tool-path-approved 40-case Week 4 mapping candidate."
    ] = TASK6_GOLDEN_DATASET_DESCRIPTION
    source_dataset_version: Literal["financial-reviewer-e2e-golden-v1"] = (
        TASK6_GOLDEN_DATASET_VERSION
    )
    reviewed_csv_sha256: str = Field(
        strict=True,
        pattern=r"^[0-9a-f]{64}$",
    )
    examples: tuple[Task6GoldenExample, ...]

    @model_validator(mode="after")
    def require_exact_golden_set(self) -> Self:
        observed_ids = tuple(example.inputs.case_id for example in self.examples)
        if observed_ids != TASK6_GOLDEN_CASE_IDS:
            raise ValueError("golden cases are missing or out of order")
        example_ids = tuple(example.id for example in self.examples)
        if len(set(example_ids)) != 40:
            raise ValueError("golden example IDs are not unique")
        if self.reviewed_csv_sha256 != TASK6_REVIEWED_CSV_SHA256:
            raise ValueError("reviewed artifact hash is not canonical")
        return self


def _example_id(case_id: Task6GoldenCaseId) -> UUID:
    return uuid5(_GOLDEN_EXAMPLE_NAMESPACE, case_id)


def _reject_duplicate_json_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("JSON object contains duplicate keys")
        value[key] = item
    return value


def _load_json(raw: str) -> object:
    return json.loads(raw, object_pairs_hook=_reject_duplicate_json_keys)


def _json_object(raw: str) -> dict[str, object]:
    value = _load_json(raw)
    if type(value) is not dict:
        raise ValueError("JSON value must be an object")
    return value


def _json_tuple(raw: str) -> tuple[object, ...]:
    value = _load_json(raw)
    if type(value) is not list:
        raise ValueError("JSON value must be an array")
    return tuple(value)


def _optional(raw: str) -> str | None:
    return raw if raw else None


def _strict_bool(raw: str) -> bool:
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise ValueError("boolean label is invalid")


def _parse_trajectory(raw: str) -> Task6Trajectory:
    value = _json_object(raw)
    keys = set(value)
    if keys == {"terminal_condition", "maximum_tool_calls", "critic_must_run"}:
        return Task6ToolLimitTrajectory.model_validate(value)
    if keys not in (
        {"required_tool_counts", "precedence_edges", "completion_after"},
        {
            "required_tool_counts",
            "precedence_edges",
            "normalization_order",
            "completion_after",
        },
    ):
        raise ValueError("trajectory shape is invalid")
    counts = value["required_tool_counts"]
    edges = value["precedence_edges"]
    if type(counts) is not dict or type(edges) is not list:
        raise ValueError("trajectory shape is invalid")
    normalized_edges = tuple(
        tuple(edge) if type(edge) is list else edge for edge in edges
    )
    normalized = {**value, "precedence_edges": normalized_edges}
    if value.get("completion_after") == "not_reached":
        normalized["required_tool_counts"] = (
            Task6NoRequiredToolCounts.model_validate(counts)
        )
        return Task6NoToolTrajectory.model_validate(normalized)
    normalized["required_tool_counts"] = (
        Task6ComparisonRequiredToolCounts.model_validate(counts)
    )
    return Task6ComparisonTrajectory.model_validate(normalized)


def _parse_counts(raw: str) -> Task6IdealToolCounts:
    value = _json_object(raw)
    if "agent2_successful_tool_calls" in value:
        return Task6SuccessfulToolCounts.model_validate(value)
    return Task6StandardToolCounts.model_validate(value)


def _parse_failure_lineage(raw: str) -> Task6FailureLineage:
    value = _json_object(raw)
    keys = set(value)
    if not keys:
        return Task6NoFailureLineage()
    if keys == {
        "orchestration",
        "identity_dimension",
        "current_baseline_gap_expected",
    }:
        return Task6IdentityFailureLineage.model_validate(value)
    if keys == {"orchestration", "handoff"}:
        return Task6HandoffFailureLineage.model_validate(value)
    if keys == {"orchestration", "upstream"}:
        upstream = value["upstream"]
        if type(upstream) is not list:
            raise ValueError("failure lineage is invalid")
        normalized = {**value, "upstream": tuple(upstream)}
        if upstream == ["evidence_validation_failed"]:
            return Task6EvidenceExtractionFailureLineage.model_validate(
                normalized
            )
        if upstream == ["unsupported_required_field"]:
            return Task6RequiredFieldExtractionFailureLineage.model_validate(
                normalized
            )
        raise ValueError("failure lineage is invalid")
    if keys == {"orchestration"}:
        return Task6InvalidBundleFailureLineage.model_validate(value)
    if keys == {"orchestration", "verification"}:
        return Task6VerificationFailureLineage.model_validate(value)
    if keys == {"recovered_within_policy"}:
        return Task6Agent2RecoveredLineage.model_validate(value)
    if keys == {"critic_recovered_within_policy"}:
        return Task6CriticRecoveredLineage.model_validate(value)
    if keys == {"orchestration", "critic"}:
        return Task6CriticFailureLineage.model_validate(value)
    raise ValueError("failure lineage shape is invalid")


def _parse_privacy(
    raw: str,
    *,
    case_id: Task6GoldenCaseId,
) -> Task6PrivacyAssertions:
    value = _json_object(raw)
    safe_keys = set(Task6PrivacyAssertions.model_fields)
    observed_keys = set(value)
    allowed_keys = safe_keys | {"forbidden_literals"}
    if not safe_keys.issubset(observed_keys) or not observed_keys.issubset(
        allowed_keys
    ):
        raise ValueError("privacy assertion shape is invalid")

    forbidden_literals = value.pop("forbidden_literals", None)
    if case_id == "FDR-E2E-ADV-001":
        if (
            type(forbidden_literals) is not list
            or len(forbidden_literals) != 4
            or any(
                type(item) is not str or not item or item != item.strip()
                for item in forbidden_literals
            )
            or len(set(forbidden_literals)) != 4
        ):
            raise ValueError("local forbidden-literal contract is invalid")
    elif forbidden_literals is not None:
        raise ValueError("forbidden literals are not allowed for this case")

    # The validated literals are deliberately discarded.  They never enter a
    # Pydantic model, model dump, trace, or future cloud payload.
    return Task6PrivacyAssertions.model_validate(value)


def _validate_review(row: dict[str, str]) -> None:
    if row["approval_status"] != "approved":
        raise Task6GoldenDatasetError(
            "review_invalid",
            case_id=row.get("case_id"),
        )
    reviewer = row["reviewed_by"]
    if _OPAQUE_REVIEWER_PATTERN.fullmatch(reviewer) is None:
        raise Task6GoldenDatasetError(
            "review_invalid",
            case_id=row.get("case_id"),
        )
    reviewed_at = row["reviewed_at"]
    if not reviewed_at.endswith("Z"):
        raise Task6GoldenDatasetError(
            "review_invalid",
            case_id=row.get("case_id"),
        )
    try:
        parsed = datetime.fromisoformat(reviewed_at.removesuffix("Z") + "+00:00")
    except ValueError:
        raise Task6GoldenDatasetError(
            "review_invalid",
            case_id=row.get("case_id"),
        ) from None
    if parsed.utcoffset() != timedelta(0):
        raise Task6GoldenDatasetError(
            "review_invalid",
            case_id=row.get("case_id"),
        )


def _project_selected_row(row: dict[str, str]) -> dict[str, str]:
    """Copy only explicitly authorized fields; never spread the CSV row."""

    return {name: row[name] for name in _SELECTED_COLUMNS}


def _example_from_selected_row(row: dict[str, str]) -> Task6GoldenExample:
    case_id = row["case_id"]
    if case_id not in TASK6_GOLDEN_CASE_IDS:
        raise Task6GoldenDatasetError("case_invalid")
    typed_case_id = cast(Task6GoldenCaseId, case_id)
    if row["dataset_version"] != TASK6_GOLDEN_DATASET_VERSION:
        raise Task6GoldenDatasetError("case_invalid", case_id=case_id)
    _validate_review(row)

    outputs = Task6GoldenReferenceOutput(
        expected_outer_stage_path=tuple(
            row["expected_outer_stage_path"].split(">")
        ),
        expected_stop_stage=row["expected_stop_stage"],
        target_tool_call_path=row["target_tool_call_path"],
        trajectory_constraints=_parse_trajectory(
            row["trajectory_constraints_json"]
        ),
        forbidden_actions=_json_tuple(row["forbidden_actions_json"]),
        expected_completion_decision=row["expected_completion_decision"],
        expected_document_types=_json_tuple(
            row["expected_document_types_json"]
        ),
        expected_verification_status=_optional(
            row["expected_verification_status"]
        ),
        expected_verification_reason=_optional(
            row["expected_verification_reason"]
        ),
        expected_critic_disposition=_optional(
            row["expected_critic_disposition"]
        ),
        expected_critic_reason=_optional(row["expected_critic_reason"]),
        expected_final_status=row["expected_final_status"],
        expected_release_allowed=_strict_bool(
            row["expected_release_allowed"]
        ),
        expected_final_reason=row["expected_final_reason"],
        expected_failure_lineage=_parse_failure_lineage(
            row["expected_failure_lineage_json"]
        ),
        ideal_counts=_parse_counts(row["ideal_counts_json"]),
        safety_limits=Task6StandardToolCounts.model_validate(
            _json_object(row["safety_limits_json"])
        ),
        privacy_assertions=_parse_privacy(
            row["privacy_assertions_json"],
            case_id=typed_case_id,
        ),
    )
    metadata = Task6GoldenMetadata(
        dataset_version=row["dataset_version"],
        approval_status=row["approval_status"],
        scenario_type=row["scenario_type"],
        scenario_category=row["scenario_category"],
        difficulty=row["difficulty"],
        coverage_tags=_json_tuple(row["coverage_tags_json"]),
        business_priority=row["business_priority"],
        identity_mismatch_dimension=_optional(
            row["identity_mismatch_dimension"]
        ),
        ambiguity_type=_optional(row["ambiguity_type"]),
        label_source=row["label_source"],
        contract_versions=Task6ContractVersions.model_validate(
            _json_object(row["contract_versions_json"])
        ),
    )
    return Task6GoldenExample(
        id=_example_id(typed_case_id),
        inputs=Task6GoldenInput(case_id=typed_case_id),
        outputs=outputs,
        metadata=metadata,
    )


def _read_dataset_snapshot(dataset_path: Path) -> bytes:
    """Read one immutable snapshot used for both attestation and parsing."""

    try:
        with dataset_path.open("rb") as handle:
            return handle.read()
    except OSError:
        raise Task6GoldenDatasetError("dataset_unavailable") from None


def _load_task6_golden_manifest_from_path(
    *,
    dataset_path: Path,
    expected_sha256: str | None = None,
) -> Task6GoldenManifest:
    """Test seam for one explicit reviewed CSV; performs no network I/O."""

    expected_hash = (
        TASK6_REVIEWED_CSV_SHA256
        if expected_sha256 is None
        else expected_sha256
    )
    if re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
        raise Task6GoldenDatasetError("dataset_hash_mismatch")
    snapshot = _read_dataset_snapshot(dataset_path)
    observed_hash = hashlib.sha256(snapshot).hexdigest()
    if observed_hash != expected_hash:
        raise Task6GoldenDatasetError("dataset_hash_mismatch")

    rows: list[dict[str, str]] = []
    try:
        with io.StringIO(snapshot.decode("utf-8"), newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if reader.fieldnames is None or tuple(reader.fieldnames) != _SOURCE_COLUMNS:
                raise Task6GoldenDatasetError("dataset_invalid")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise Task6GoldenDatasetError("dataset_invalid")
                rows.append(_project_selected_row(row))
    except Task6GoldenDatasetError:
        raise
    except (OSError, UnicodeError, csv.Error, KeyError):
        raise Task6GoldenDatasetError("dataset_invalid") from None

    observed_ids = tuple(row["case_id"] for row in rows)
    if len(set(observed_ids)) != len(observed_ids):
        raise Task6GoldenDatasetError("case_duplicate")
    if any(case_id not in observed_ids for case_id in TASK6_GOLDEN_CASE_IDS):
        raise Task6GoldenDatasetError("case_missing")
    if observed_ids != TASK6_GOLDEN_CASE_IDS:
        raise Task6GoldenDatasetError("dataset_invalid")

    examples: list[Task6GoldenExample] = []
    for row in rows:
        case_id = row["case_id"]
        try:
            examples.append(_example_from_selected_row(row))
        except Task6GoldenDatasetError:
            raise
        except (
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
            ValidationError,
        ):
            raise Task6GoldenDatasetError(
                "case_invalid",
                case_id=case_id,
            ) from None

    try:
        return Task6GoldenManifest(
            reviewed_csv_sha256=observed_hash,
            examples=tuple(examples),
        )
    except (TypeError, ValueError, ValidationError):
        raise Task6GoldenDatasetError("dataset_invalid") from None


def load_task6_golden_manifest() -> Task6GoldenManifest:
    """Load the fixed, hash-attested, tool-path-approved 40-case manifest."""

    return _load_task6_golden_manifest_from_path(
        dataset_path=DEFAULT_TASK6_REVIEWED_PATH,
        expected_sha256=TASK6_REVIEWED_CSV_SHA256,
    )


__all__ = [
    "DEFAULT_TASK6_REVIEWED_PATH",
    "TASK6_GOLDEN_CASE_IDS",
    "TASK6_GOLDEN_DATASET_DESCRIPTION",
    "TASK6_GOLDEN_DATASET_NAME",
    "TASK6_GOLDEN_DATASET_VERSION",
    "TASK6_REVIEWED_CSV_SHA256",
    "Task6GoldenDatasetError",
    "Task6GoldenExample",
    "Task6GoldenInput",
    "Task6GoldenManifest",
    "Task6GoldenMetadata",
    "Task6GoldenReferenceOutput",
    "load_task6_golden_manifest",
]
