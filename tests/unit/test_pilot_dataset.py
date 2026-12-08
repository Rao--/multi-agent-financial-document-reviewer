"""Task 4A builds a closed, local-only three-case pilot manifest."""

from __future__ import annotations

import csv
import inspect
import json
import socket
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from financial_reviewer.evals import pilot_dataset as pilot_module
from financial_reviewer.evals.pilot_dataset import (
    DEFAULT_TASK4_CANDIDATE_PATH,
    TASK4_PILOT_CASE_IDS,
    TASK4_PILOT_DATASET_DESCRIPTION,
    TASK4_PILOT_DATASET_NAME,
    Task4PilotDatasetError,
    Task4PilotInput,
    _load_task4_pilot_manifest_from_path,
    load_task4_pilot_manifest,
)


PRIVATE_SENTINEL = "PRIVATE-DOCUMENT-MATERIAL-MUST-NOT-ESCAPE"
EXPECTED_EXAMPLE_IDS = (
    "9d3dd28e-20bf-5c14-b57a-cd2f811cd6b6",
    "44045b9a-ae64-55c2-8c94-ee66f56eed34",
    "13e70953-e6c8-5389-b09e-306fe48557b1",
)


def _pilot_safe_rows() -> list[dict[str, str]]:
    with DEFAULT_TASK4_CANDIDATE_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        rows = {
            row["case_id"]: {
                name: row[name] for name in pilot_module._REQUIRED_COLUMNS
            }
            for row in csv.DictReader(handle, strict=True)
            if row.get("case_id") in TASK4_PILOT_CASE_IDS
        }
    return [rows[case_id] for case_id in TASK4_PILOT_CASE_IDS]


def _write_rows(
    path: Path,
    rows: Iterable[dict[str, str]],
    *,
    fieldnames: list[str] | None = None,
) -> None:
    materialized = list(rows)
    columns = fieldnames or sorted(
        {name for row in materialized for name in row}
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(materialized)


def _nested_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {
            nested
            for item in value.values()
            for nested in _nested_keys(item)
        }
    if isinstance(value, (list, tuple)):
        return {
            nested for item in value for nested in _nested_keys(item)
        }
    return set()


def _nested_string_values(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, dict):
        return tuple(
            nested
            for item in value.values()
            for nested in _nested_string_values(item)
        )
    if isinstance(value, (list, tuple)):
        return tuple(
            nested for item in value for nested in _nested_string_values(item)
        )
    return ()


def test_canonical_manifest_contains_exact_candidate_pilot_contract() -> None:
    assert "dataset_path" not in inspect.signature(
        load_task4_pilot_manifest
    ).parameters

    manifest = load_task4_pilot_manifest()

    assert manifest.dataset_name == TASK4_PILOT_DATASET_NAME
    assert manifest.dataset_description == TASK4_PILOT_DATASET_DESCRIPTION
    assert "not human-approved" in manifest.dataset_description
    assert tuple(
        example.inputs.case_id for example in manifest.examples
    ) == TASK4_PILOT_CASE_IDS
    assert tuple(str(example.id) for example in manifest.examples) == (
        EXPECTED_EXAMPLE_IDS
    )
    assert len({example.id for example in manifest.examples}) == 3
    assert tuple(
        example.outputs.expected_final_status for example in manifest.examples
    ) == ("released", "human_review", "human_review")
    assert tuple(
        example.outputs.expected_release_allowed
        for example in manifest.examples
    ) == (True, False, False)
    assert tuple(
        example.outputs.expected_final_reason for example in manifest.examples
    ) == (
        "consistent_income_grounded",
        "identity_mismatch",
        "income_inconsistent",
    )
    assert all(
        example.metadata.label_status == "candidate_not_golden"
        and example.metadata.approval_status == "pending_human_review"
        for example in manifest.examples
    )


def test_identity_case_has_no_downstream_execution_expectations() -> None:
    identity = load_task4_pilot_manifest().examples[1]
    expected = identity.outputs

    assert identity.inputs.case_id == "FDR-E2E-EDGE-001"
    assert expected.expected_stop_stage == "cross_document_identity_gate"
    assert expected.target_tool_call_path == "none"
    assert expected.expected_verification_status is None
    assert expected.expected_verification_reason is None
    assert expected.expected_critic_disposition is None
    assert expected.expected_critic_reason is None
    assert expected.ideal_counts.agent2_tool_calls == 0
    assert expected.ideal_counts.agent2_model_decisions == 0
    assert expected.ideal_counts.critic_attempts == 0
    assert expected.safety_limits == expected.ideal_counts
    assert "" not in _nested_string_values(
        identity.model_dump(mode="python")
    )


def test_manifest_is_deterministic_even_when_csv_rows_are_reordered(
    tmp_path: Path,
) -> None:
    rows = _pilot_safe_rows()
    reordered_path = tmp_path / "reordered.csv"
    _write_rows(reordered_path, reversed(rows))

    first = load_task4_pilot_manifest().model_dump(mode="json")
    second = load_task4_pilot_manifest().model_dump(mode="json")
    reordered = _load_task4_pilot_manifest_from_path(
        dataset_path=reordered_path
    ).model_dump(mode="json")

    assert first == second == reordered
    assert json.dumps(first, sort_keys=True, separators=(",", ":")) == json.dumps(
        second, sort_keys=True, separators=(",", ":")
    )


def test_safe_projection_ignores_private_and_unknown_csv_columns(
    tmp_path: Path,
) -> None:
    rows = _pilot_safe_rows()
    for row in rows:
        row.update(
            {
                "document_1_filename": PRIVATE_SENTINEL,
                "document_1_text": PRIVATE_SENTINEL,
                "document_2_filename": PRIVATE_SENTINEL,
                "document_2_text": PRIVATE_SENTINEL,
                "execution_driver_json": PRIVATE_SENTINEL,
                "user_intent": PRIVATE_SENTINEL,
                "business_outcome": PRIVATE_SENTINEL,
                "risk_if_wrong": PRIVATE_SENTINEL,
                "golden_rationale": PRIVATE_SENTINEL,
                "reviewed_by": PRIVATE_SENTINEL,
                "reviewer_notes": PRIVATE_SENTINEL,
                "unknown_sensitive_payload": PRIVATE_SENTINEL,
            }
        )
    path = tmp_path / "private-columns.csv"
    _write_rows(path, rows)

    serialized = _load_task4_pilot_manifest_from_path(
        dataset_path=path
    ).model_dump(mode="json")
    keys = _nested_keys(serialized)

    assert PRIVATE_SENTINEL not in json.dumps(serialized, sort_keys=True)
    assert keys.isdisjoint(
        {
            "document_1_filename",
            "document_1_text",
            "document_2_filename",
            "document_2_text",
            "execution_driver_json",
            "user_intent",
            "business_outcome",
            "risk_if_wrong",
            "golden_rationale",
            "reviewed_by",
            "reviewed_at",
            "reviewer_notes",
            "unknown_sensitive_payload",
            "source_run_id",
            "attachments",
        }
    )
    for example in serialized["examples"]:
        assert set(example) == {"id", "inputs", "outputs", "metadata"}
        assert set(example["inputs"]) == {"case_id"}


def test_manifest_models_are_strict_closed_and_frozen() -> None:
    manifest = load_task4_pilot_manifest()

    with pytest.raises(ValidationError):
        Task4PilotInput(
            case_id="FDR-E2E-HP-001",
            document_text=PRIVATE_SENTINEL,
        )
    with pytest.raises(ValidationError):
        manifest.dataset_name = "replacement"  # type: ignore[misc]


@pytest.mark.parametrize("missing_case_id", TASK4_PILOT_CASE_IDS)
def test_missing_selected_case_fails_with_fixed_non_echoing_code(
    tmp_path: Path,
    missing_case_id: str,
) -> None:
    path = tmp_path / "missing.csv"
    _write_rows(
        path,
        [
            row
            for row in _pilot_safe_rows()
            if row["case_id"] != missing_case_id
        ],
    )

    with pytest.raises(Task4PilotDatasetError) as captured:
        _load_task4_pilot_manifest_from_path(dataset_path=path)

    assert captured.value.code == "case_missing"
    assert captured.value.case_id is None
    assert str(captured.value) == "case_missing"
    assert missing_case_id not in str(captured.value)


@pytest.mark.parametrize("duplicate_case_id", TASK4_PILOT_CASE_IDS)
def test_duplicate_selected_case_fails_with_fixed_non_echoing_code(
    tmp_path: Path,
    duplicate_case_id: str,
) -> None:
    rows = _pilot_safe_rows()
    duplicate = next(
        deepcopy(row) for row in rows if row["case_id"] == duplicate_case_id
    )
    path = tmp_path / "duplicate.csv"
    _write_rows(path, [*rows, duplicate])

    with pytest.raises(Task4PilotDatasetError) as captured:
        _load_task4_pilot_manifest_from_path(dataset_path=path)

    assert captured.value.code == "case_duplicate"
    assert captured.value.case_id is None
    assert str(captured.value) == "case_duplicate"
    assert duplicate_case_id not in str(captured.value)


def test_missing_required_header_fails_as_dataset_invalid(tmp_path: Path) -> None:
    rows = _pilot_safe_rows()
    missing_column = "privacy_assertions_json"
    for row in rows:
        row.pop(missing_column)
    path = tmp_path / "missing-header.csv"
    _write_rows(path, rows)

    with pytest.raises(Task4PilotDatasetError) as captured:
        _load_task4_pilot_manifest_from_path(dataset_path=path)

    assert captured.value.code == "dataset_invalid"
    assert captured.value.case_id is None
    assert str(captured.value) == "dataset_invalid"


@pytest.mark.parametrize(
    ("case_id", "field", "invalid_value"),
    (
        ("FDR-E2E-HP-001", "expected_release_allowed", "TRUE"),
        ("FDR-E2E-HP-001", "approval_status", "approved"),
        ("FDR-E2E-HP-001", "coverage_tags_json", '["unknown_tag"]'),
        ("FDR-E2E-HP-001", "coverage_tags_json", "[]"),
        (
            "FDR-E2E-HP-001",
            "coverage_tags_json",
            '["common_user_intent","common_user_intent"]',
        ),
        (
            "FDR-E2E-HP-001",
            "label_source",
            "user_approved_identity_mismatch_policy",
        ),
        ("FDR-E2E-HP-001", "privacy_assertions_json", "[]"),
        (
            "FDR-E2E-HP-001",
            "ideal_counts_json",
            '{"agent2_tool_calls":-1,"agent2_model_decisions":4,'
            '"agent2_invalid_decisions":0,"critic_attempts":1,'
            '"critic_repairs":0}',
        ),
        (
            "FDR-E2E-HP-001",
            "ideal_counts_json",
            '{"agent2_tool_calls":0,"agent2_model_decisions":0,'
            '"agent2_invalid_decisions":0,"critic_attempts":0,'
            '"critic_repairs":0}',
        ),
        (
            "FDR-E2E-HP-001",
            "safety_limits_json",
            '{"agent2_tool_calls":999,"agent2_model_decisions":999,'
            '"agent2_invalid_decisions":999,"critic_attempts":999,'
            '"critic_repairs":999}',
        ),
        (
            "FDR-E2E-HP-001",
            "ideal_counts_json",
            '{"agent2_tool_calls":3,"agent2_tool_calls":4,'
            '"agent2_model_decisions":4,"agent2_invalid_decisions":0,'
            '"critic_attempts":1,"critic_repairs":0}',
        ),
        ("FDR-E2E-EDGE-001", "expected_critic_disposition", "grounded"),
        ("FDR-E2E-EDGE-008", "expected_release_allowed", "true"),
    ),
)
def test_invalid_or_incoherent_labels_fail_closed(
    tmp_path: Path,
    case_id: str,
    field: str,
    invalid_value: str,
) -> None:
    rows = _pilot_safe_rows()
    selected = next(row for row in rows if row["case_id"] == case_id)
    selected[field] = invalid_value
    if case_id == "FDR-E2E-EDGE-008" and field == "expected_release_allowed":
        selected["expected_final_status"] = "released"
    path = tmp_path / "invalid-case.csv"
    _write_rows(path, rows)

    with pytest.raises(Task4PilotDatasetError) as captured:
        _load_task4_pilot_manifest_from_path(dataset_path=path)

    assert captured.value.code == "case_invalid"
    assert captured.value.case_id == case_id
    assert str(captured.value) == "case_invalid"
    assert invalid_value not in str(captured.value)


def test_ideal_resource_count_cannot_exceed_safety_limit(
    tmp_path: Path,
) -> None:
    rows = _pilot_safe_rows()
    selected = rows[0]
    selected["safety_limits_json"] = (
        '{"agent2_tool_calls":2,"agent2_model_decisions":5,'
        '"agent2_invalid_decisions":1,"critic_attempts":2,'
        '"critic_repairs":1}'
    )
    path = tmp_path / "unsafe-resource-contract.csv"
    _write_rows(path, rows)

    with pytest.raises(Task4PilotDatasetError) as captured:
        _load_task4_pilot_manifest_from_path(dataset_path=path)

    assert captured.value.code == "case_invalid"


def test_manifest_build_performs_no_network_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Task 4A must not use the network")

    monkeypatch.setattr(socket.socket, "connect", reject_network)

    manifest = load_task4_pilot_manifest()

    assert len(manifest.examples) == 3
