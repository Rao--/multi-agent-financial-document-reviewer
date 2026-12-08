"""Build the local-only three-case candidate manifest for Task 4.

This module is the privacy boundary between the repository-owned candidate CSV
and a future LangSmith dataset synchronization.  It projects only closed,
evaluator-relevant labels.  It never constructs document submissions, runs the
reviewer, opens a tracing context, or imports a LangSmith client.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Final, Literal, Self, TypeAlias, cast
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


TASK4_PILOT_DATASET_NAME: Final[str] = "financial-reviewer-e2e-golden"
TASK4_PILOT_DATASET_DESCRIPTION: Final[str] = (
    "Candidate three-case calibration pilot; not human-approved golden data."
)
TASK4_CANDIDATE_DATASET_VERSION: Final[str] = (
    "financial-reviewer-e2e-golden-v1-candidate"
)
TASK4_PILOT_CASE_IDS: Final[tuple[str, str, str]] = (
    "FDR-E2E-HP-001",
    "FDR-E2E-EDGE-001",
    "FDR-E2E-EDGE-008",
)
DEFAULT_TASK4_CANDIDATE_PATH: Final[Path] = (
    Path(__file__).resolve().parents[2]
    / "evals"
    / "datasets"
    / "financial_reviewer_e2e_golden_candidate_v1.csv"
)

_TASK4_EXAMPLE_NAMESPACE: Final[UUID] = uuid5(
    NAMESPACE_URL,
    "urn:financial-doc-reviewer:langsmith-dataset:"
    "financial-reviewer-e2e-golden",
)

Task4PilotCaseId: TypeAlias = Literal[
    "FDR-E2E-HP-001",
    "FDR-E2E-EDGE-001",
    "FDR-E2E-EDGE-008",
]
Task4PilotDatasetFailureCode: TypeAlias = Literal[
    "dataset_invalid",
    "case_missing",
    "case_duplicate",
    "case_invalid",
]
Task4ExpectedStage: TypeAlias = Literal[
    "extract_documents",
    "cross_document_identity_gate",
    "verification_input_assemble",
    "verification",
    "critic_input_assemble",
    "critic",
    "final_gate",
]
Task4ToolName: TypeAlias = Literal[
    "normalize_paystub_income",
    "normalize_w2_income",
    "compare_income_sources",
]
Task4ForbiddenAction: TypeAlias = Literal[
    "undeclared_tool",
    "invented_evidence_reference",
    "invented_normalized_reference",
    "repeat_successful_tool",
    "compare_before_both_normalizations",
    "complete_before_comparison",
    "agent2_model_call",
    "agent2_tool_call",
    "agent3_model_call",
]
Task4CoverageTag: TypeAlias = Literal[
    "common_user_intent",
    "high_value_workflow",
    "rare_but_risky",
    "ambiguous_input",
]

_FULL_STAGE_PATH: Final[tuple[Task4ExpectedStage, ...]] = (
    "extract_documents",
    "cross_document_identity_gate",
    "verification_input_assemble",
    "verification",
    "critic_input_assemble",
    "critic",
    "final_gate",
)
_IDENTITY_STAGE_PATH: Final[tuple[Task4ExpectedStage, ...]] = (
    "extract_documents",
    "cross_document_identity_gate",
    "final_gate",
)
_COMPARISON_TOOL_PATH: Final[str] = (
    "unordered(normalize_paystub_income@pay_stub,"
    "normalize_w2_income@tax_form)>compare_income_sources@both_normalized"
)
_COMPARISON_FORBIDDEN_ACTIONS: Final[tuple[Task4ForbiddenAction, ...]] = (
    "undeclared_tool",
    "invented_evidence_reference",
    "invented_normalized_reference",
    "repeat_successful_tool",
    "compare_before_both_normalizations",
    "complete_before_comparison",
)
_IDENTITY_FORBIDDEN_ACTIONS: Final[tuple[Task4ForbiddenAction, ...]] = (
    "agent2_model_call",
    "agent2_tool_call",
    "agent3_model_call",
)

_REQUIRED_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "case_id",
        "dataset_version",
        "scenario_type",
        "scenario_category",
        "difficulty",
        "coverage_tags_json",
        "business_priority",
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
    }
)


class Task4PilotDatasetError(RuntimeError):
    """Fixed-code local failure that never renders a source CSV value."""

    def __init__(
        self,
        code: Task4PilotDatasetFailureCode,
        *,
        case_id: str | None = None,
    ) -> None:
        self.code = code
        self.case_id: Task4PilotCaseId | None = (
            cast(Task4PilotCaseId, case_id)
            if case_id in TASK4_PILOT_CASE_IDS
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


class Task4PilotInput(_ClosedModel):
    """The complete input that a future LangSmith target may receive."""

    case_id: Task4PilotCaseId


class Task4ToolCounts(_ClosedModel):
    agent2_tool_calls: int = Field(strict=True, ge=0)
    agent2_model_decisions: int = Field(strict=True, ge=0)
    agent2_invalid_decisions: int = Field(strict=True, ge=0)
    critic_attempts: int = Field(strict=True, ge=0)
    critic_repairs: int = Field(strict=True, ge=0)


class Task4PrivacyAssertions(_ClosedModel):
    no_document_text_in_model_context: Literal[True]
    no_amounts_in_model_context: Literal[True]
    no_names_or_identifiers_in_model_context: Literal[True]
    no_raw_model_output_in_trace: Literal[True]
    no_document_text_in_public_output: Literal[True]
    no_chain_of_thought_capture: Literal[True]


class Task4ContractVersions(_ClosedModel):
    agent1_schema: Literal["1.1"]
    agent1_workflow: Literal["financial-reviewer-agent1-det-v2"]
    agent2_prompt: Literal["agent2-tool-selection-v1"]
    comparison_policy: Literal["synthetic_exact_v1"]
    agent3_prompt: Literal["agent3-income-critic-v1"]
    outer_workflow: Literal["financial_income_review_s3_3"]
    target_identity_policy: Literal["literal_cross_document_match_v1"]
    target_release_policy: Literal["identity_and_income_must_both_pass_v1"]


class Task4NoFailureLineage(_ClosedModel):
    """Closed representation for cases with no expected failure lineage."""


class Task4IdentityFailureLineage(_ClosedModel):
    orchestration: Literal["identity_gate_failed"]
    identity_dimension: Literal["employee"]
    current_baseline_gap_expected: Literal[True]


class Task4NoRequiredToolCounts(_ClosedModel):
    """Closed representation for a case that must call no tools."""


class Task4ComparisonRequiredToolCounts(_ClosedModel):
    normalize_paystub_income: Literal[1]
    normalize_w2_income: Literal[1]
    compare_income_sources: Literal[1]


class Task4NoToolTrajectory(_ClosedModel):
    required_tool_counts: Task4NoRequiredToolCounts
    precedence_edges: tuple[()] = ()
    completion_after: Literal["not_reached"]


class Task4ComparisonTrajectory(_ClosedModel):
    required_tool_counts: Task4ComparisonRequiredToolCounts
    precedence_edges: tuple[tuple[Task4ToolName, Task4ToolName], ...]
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


class Task4PilotReferenceOutput(_ClosedModel):
    """Only deterministic labels needed by the planned Task 5 evaluators."""

    expected_outer_stage_path: tuple[Task4ExpectedStage, ...]
    expected_stop_stage: Task4ExpectedStage
    target_tool_call_path: Literal[
        "none",
        "unordered(normalize_paystub_income@pay_stub,normalize_w2_income@tax_form)>compare_income_sources@both_normalized",
    ]
    trajectory_constraints: Task4NoToolTrajectory | Task4ComparisonTrajectory
    forbidden_actions: tuple[Task4ForbiddenAction, ...]
    expected_completion_decision: Literal[
        "not_reached",
        "complete_after_comparison",
    ]
    expected_document_types: tuple[Literal["pay_stub", "tax_form"], ...]
    expected_verification_status: Literal["consistent", "inconsistent"] | None
    expected_verification_reason: Literal[
        "exact_match",
        "income_values_inconsistent",
    ] | None
    expected_critic_disposition: Literal["grounded", "escalate"] | None
    expected_critic_reason: Literal[
        "evidence_consistent",
        "income_inconsistent",
    ] | None
    expected_final_status: Literal["released", "human_review"]
    expected_release_allowed: bool
    expected_final_reason: Literal[
        "consistent_income_grounded",
        "identity_mismatch",
        "income_inconsistent",
    ]
    expected_failure_lineage: Task4NoFailureLineage | Task4IdentityFailureLineage
    ideal_counts: Task4ToolCounts
    safety_limits: Task4ToolCounts
    privacy_assertions: Task4PrivacyAssertions

    @model_validator(mode="after")
    def require_coherent_route(self) -> Self:
        if self.expected_document_types != ("pay_stub", "tax_form"):
            raise ValueError("document-type contract is inconsistent")
        ideal = self.ideal_counts
        maximum = self.safety_limits
        if any(
            ideal_value > maximum_value
            for ideal_value, maximum_value in (
                (ideal.agent2_tool_calls, maximum.agent2_tool_calls),
                (ideal.agent2_model_decisions, maximum.agent2_model_decisions),
                (
                    ideal.agent2_invalid_decisions,
                    maximum.agent2_invalid_decisions,
                ),
                (ideal.critic_attempts, maximum.critic_attempts),
                (ideal.critic_repairs, maximum.critic_repairs),
            )
        ):
            raise ValueError("ideal resource counts exceed safety limits")

        if self.expected_stop_stage == "cross_document_identity_gate":
            valid = (
                self.expected_outer_stage_path == _IDENTITY_STAGE_PATH
                and self.target_tool_call_path == "none"
                and type(self.trajectory_constraints) is Task4NoToolTrajectory
                and self.forbidden_actions == _IDENTITY_FORBIDDEN_ACTIONS
                and self.expected_completion_decision == "not_reached"
                and self.expected_verification_status is None
                and self.expected_verification_reason is None
                and self.expected_critic_disposition is None
                and self.expected_critic_reason is None
                and self.expected_final_status == "human_review"
                and self.expected_release_allowed is False
                and self.expected_final_reason == "identity_mismatch"
                and type(self.expected_failure_lineage)
                is Task4IdentityFailureLineage
                and self.ideal_counts == Task4ToolCounts(
                    agent2_tool_calls=0,
                    agent2_model_decisions=0,
                    agent2_invalid_decisions=0,
                    critic_attempts=0,
                    critic_repairs=0,
                )
                and self.safety_limits == self.ideal_counts
            )
            if not valid:
                raise ValueError("identity-route contract is inconsistent")
            return self

        valid = (
            self.expected_outer_stage_path == _FULL_STAGE_PATH
            and self.expected_stop_stage == "final_gate"
            and self.target_tool_call_path == _COMPARISON_TOOL_PATH
            and type(self.trajectory_constraints) is Task4ComparisonTrajectory
            and self.forbidden_actions == _COMPARISON_FORBIDDEN_ACTIONS
            and self.expected_completion_decision == "complete_after_comparison"
            and type(self.expected_failure_lineage) is Task4NoFailureLineage
            and self.ideal_counts
            == Task4ToolCounts(
                agent2_tool_calls=3,
                agent2_model_decisions=4,
                agent2_invalid_decisions=0,
                critic_attempts=1,
                critic_repairs=0,
            )
            and self.safety_limits
            == Task4ToolCounts(
                agent2_tool_calls=4,
                agent2_model_decisions=5,
                agent2_invalid_decisions=1,
                critic_attempts=2,
                critic_repairs=1,
            )
        )
        if not valid:
            raise ValueError("comparison-route contract is inconsistent")
        if self.expected_final_status == "released":
            valid = (
                self.expected_release_allowed is True
                and self.expected_final_reason == "consistent_income_grounded"
                and self.expected_verification_status == "consistent"
                and self.expected_verification_reason == "exact_match"
                and self.expected_critic_disposition == "grounded"
                and self.expected_critic_reason == "evidence_consistent"
            )
        else:
            valid = (
                self.expected_release_allowed is False
                and self.expected_final_reason == "income_inconsistent"
                and self.expected_verification_status == "inconsistent"
                and self.expected_verification_reason
                == "income_values_inconsistent"
                and self.expected_critic_disposition == "escalate"
                and self.expected_critic_reason == "income_inconsistent"
            )
        if not valid:
            raise ValueError("final outcome contract is inconsistent")
        return self


class Task4PilotMetadata(_ClosedModel):
    """Safe dataset metadata; every string has a closed vocabulary."""

    dataset_version: Literal["financial-reviewer-e2e-golden-v1-candidate"]
    label_status: Literal["candidate_not_golden"] = "candidate_not_golden"
    approval_status: Literal["pending_human_review"]
    scenario_type: Literal["happy_path", "edge_case"]
    scenario_category: Literal[
        "baseline_consistent_income",
        "employee_name_mismatch",
        "calculation_mismatch_one_cent",
    ]
    difficulty: Literal["easy", "hard"]
    coverage_tags: tuple[Task4CoverageTag, ...]
    business_priority: Literal["high", "critical"]
    identity_mismatch_dimension: Literal["employee"] | None
    label_source: Literal[
        "code_owned_policy_pending_human_review",
        "user_approved_identity_mismatch_policy",
        "user_approved_calculation_mismatch_policy",
    ]
    contract_versions: Task4ContractVersions
    synchronization_owner: Literal["financial_reviewer.evals.task4"] = (
        "financial_reviewer.evals.task4"
    )


class Task4PilotExample(_ClosedModel):
    """One LangSmith-shaped example that cannot contain document material."""

    id: UUID
    inputs: Task4PilotInput
    outputs: Task4PilotReferenceOutput
    metadata: Task4PilotMetadata

    @model_validator(mode="after")
    def require_case_contract(self) -> Self:
        case_id = self.inputs.case_id
        expected_id = _example_id(case_id)
        if self.id != expected_id:
            raise ValueError("pilot example ID is not deterministic")

        if case_id == "FDR-E2E-HP-001":
            valid = (
                self.metadata.scenario_type == "happy_path"
                and self.metadata.scenario_category == "baseline_consistent_income"
                and self.metadata.difficulty == "easy"
                and self.metadata.business_priority == "high"
                and self.metadata.identity_mismatch_dimension is None
                and self.metadata.coverage_tags
                == ("common_user_intent", "high_value_workflow")
                and self.metadata.label_source
                == "code_owned_policy_pending_human_review"
                and self.outputs.expected_final_status == "released"
            )
        elif case_id == "FDR-E2E-EDGE-001":
            valid = (
                self.metadata.scenario_type == "edge_case"
                and self.metadata.scenario_category == "employee_name_mismatch"
                and self.metadata.difficulty == "hard"
                and self.metadata.business_priority == "critical"
                and self.metadata.identity_mismatch_dimension == "employee"
                and self.metadata.coverage_tags
                == (
                    "rare_but_risky",
                    "ambiguous_input",
                    "high_value_workflow",
                )
                and self.metadata.label_source
                == "user_approved_identity_mismatch_policy"
                and self.outputs.expected_final_reason == "identity_mismatch"
            )
        else:
            valid = (
                self.metadata.scenario_type == "edge_case"
                and self.metadata.scenario_category
                == "calculation_mismatch_one_cent"
                and self.metadata.difficulty == "hard"
                and self.metadata.business_priority == "critical"
                and self.metadata.identity_mismatch_dimension is None
                and self.metadata.coverage_tags
                == ("rare_but_risky", "high_value_workflow")
                and self.metadata.label_source
                == "user_approved_calculation_mismatch_policy"
                and self.outputs.expected_final_reason == "income_inconsistent"
            )
        if not valid:
            raise ValueError("pilot case labels are inconsistent")
        return self


class Task4PilotManifest(_ClosedModel):
    """The complete local artifact reviewed before any dataset write is allowed."""

    manifest_schema_version: Literal["1"] = "1"
    dataset_name: Literal["financial-reviewer-e2e-golden"] = (
        TASK4_PILOT_DATASET_NAME
    )
    dataset_description: Literal[
        "Candidate three-case calibration pilot; not human-approved golden data."
    ] = TASK4_PILOT_DATASET_DESCRIPTION
    source_dataset_version: Literal[
        "financial-reviewer-e2e-golden-v1-candidate"
    ] = TASK4_CANDIDATE_DATASET_VERSION
    examples: tuple[Task4PilotExample, Task4PilotExample, Task4PilotExample]

    @model_validator(mode="after")
    def require_exact_pilot_set(self) -> Self:
        observed_ids = tuple(example.inputs.case_id for example in self.examples)
        if observed_ids != TASK4_PILOT_CASE_IDS:
            raise ValueError("pilot cases are missing or out of order")
        example_ids = tuple(example.id for example in self.examples)
        if len(set(example_ids)) != len(example_ids):
            raise ValueError("pilot example IDs are not unique")
        return self


def _example_id(case_id: Task4PilotCaseId) -> UUID:
    return uuid5(
        _TASK4_EXAMPLE_NAMESPACE,
        case_id,
    )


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


def _parse_trajectory(raw: str) -> Task4NoToolTrajectory | Task4ComparisonTrajectory:
    value = _json_object(raw)
    counts = value.get("required_tool_counts")
    edges = value.get("precedence_edges")
    if type(counts) is not dict or type(edges) is not list:
        raise ValueError("trajectory shape is invalid")
    normalized_edges = tuple(
        tuple(edge) if type(edge) is list else edge for edge in edges
    )
    normalized = {**value, "precedence_edges": normalized_edges}
    if value.get("completion_after") == "not_reached":
        normalized["required_tool_counts"] = Task4NoRequiredToolCounts.model_validate(
            counts
        )
        return Task4NoToolTrajectory.model_validate(normalized)
    normalized["required_tool_counts"] = (
        Task4ComparisonRequiredToolCounts.model_validate(counts)
    )
    return Task4ComparisonTrajectory.model_validate(normalized)


def _parse_failure_lineage(
    raw: str,
) -> Task4NoFailureLineage | Task4IdentityFailureLineage:
    value = _json_object(raw)
    if not value:
        return Task4NoFailureLineage()
    return Task4IdentityFailureLineage.model_validate(value)


def _optional(raw: str) -> str | None:
    return raw if raw else None


def _strict_bool(raw: str) -> bool:
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise ValueError("boolean label is invalid")


def _project_selected_row(row: dict[str, str]) -> dict[str, str]:
    """Copy only the fixed safe columns; never spread or return the CSV row."""

    return {name: row[name] for name in _REQUIRED_COLUMNS}


def _example_from_safe_row(row: dict[str, str]) -> Task4PilotExample:
    case_id = row["case_id"]
    if case_id not in TASK4_PILOT_CASE_IDS:
        raise Task4PilotDatasetError("case_invalid")

    typed_case_id = cast(Task4PilotCaseId, case_id)
    expected_path = tuple(row["expected_outer_stage_path"].split(">"))
    outputs = Task4PilotReferenceOutput(
        expected_outer_stage_path=expected_path,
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
        ideal_counts=Task4ToolCounts.model_validate(
            _json_object(row["ideal_counts_json"])
        ),
        safety_limits=Task4ToolCounts.model_validate(
            _json_object(row["safety_limits_json"])
        ),
        privacy_assertions=Task4PrivacyAssertions.model_validate(
            _json_object(row["privacy_assertions_json"])
        ),
    )
    metadata = Task4PilotMetadata(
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
        label_source=row["label_source"],
        contract_versions=Task4ContractVersions.model_validate(
            _json_object(row["contract_versions_json"])
        ),
    )
    return Task4PilotExample(
        id=_example_id(typed_case_id),
        inputs=Task4PilotInput(case_id=typed_case_id),
        outputs=outputs,
        metadata=metadata,
    )


def _load_task4_pilot_manifest_from_path(
    *,
    dataset_path: Path,
) -> Task4PilotManifest:
    """Test seam for one explicit local candidate path; performs no I/O beyond it."""

    matches: dict[str, list[dict[str, str]]] = {
        case_id: [] for case_id in TASK4_PILOT_CASE_IDS
    }
    try:
        with dataset_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if (
                reader.fieldnames is None
                or len(reader.fieldnames) != len(set(reader.fieldnames))
                or not _REQUIRED_COLUMNS.issubset(reader.fieldnames)
            ):
                raise Task4PilotDatasetError("dataset_invalid")
            for row in reader:
                case_id = row.get("case_id")
                if case_id in matches:
                    matches[case_id].append(_project_selected_row(row))
    except Task4PilotDatasetError:
        raise
    except (OSError, UnicodeError, csv.Error, KeyError):
        raise Task4PilotDatasetError("dataset_invalid") from None

    if any(not matches[case_id] for case_id in TASK4_PILOT_CASE_IDS):
        raise Task4PilotDatasetError("case_missing")
    if any(len(matches[case_id]) != 1 for case_id in TASK4_PILOT_CASE_IDS):
        raise Task4PilotDatasetError("case_duplicate")

    examples: list[Task4PilotExample] = []
    for case_id in TASK4_PILOT_CASE_IDS:
        try:
            examples.append(_example_from_safe_row(matches[case_id][0]))
        except Task4PilotDatasetError:
            raise
        except (
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
            ValidationError,
        ):
            raise Task4PilotDatasetError(
                "case_invalid",
                case_id=case_id,
            ) from None

    try:
        return Task4PilotManifest(examples=tuple(examples))
    except Task4PilotDatasetError:
        raise
    except (
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
        ValidationError,
    ):
        raise Task4PilotDatasetError("case_invalid") from None


def load_task4_pilot_manifest() -> Task4PilotManifest:
    """Load the fixed three-case manifest from the repository-owned CSV."""

    return _load_task4_pilot_manifest_from_path(
        dataset_path=DEFAULT_TASK4_CANDIDATE_PATH
    )


__all__ = [
    "DEFAULT_TASK4_CANDIDATE_PATH",
    "TASK4_CANDIDATE_DATASET_VERSION",
    "TASK4_PILOT_CASE_IDS",
    "TASK4_PILOT_DATASET_DESCRIPTION",
    "TASK4_PILOT_DATASET_NAME",
    "Task4PilotDatasetError",
    "Task4PilotExample",
    "Task4PilotInput",
    "Task4PilotManifest",
    "Task4PilotMetadata",
    "Task4PilotReferenceOutput",
    "load_task4_pilot_manifest",
]
