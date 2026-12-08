"""Task 6A builds one tool-path-reviewed, local-only 40-case manifest.

These tests define the trust boundary before any LangSmith synchronization:
the canonical reviewed CSV is hash-attested, every label is parsed into a
closed schema, and the serialized projection contains only evaluator-safe
fields.  Dataset synchronization belongs to a later adapter and is
deliberately absent here.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import inspect
import io
import json
import socket
from collections.abc import Callable, Iterable
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from financial_reviewer.evals import golden_dataset as golden_module
from financial_reviewer.evals.golden_dataset import (
    DEFAULT_TASK6_REVIEWED_PATH,
    TASK6_GOLDEN_CASE_IDS,
    TASK6_GOLDEN_DATASET_NAME,
    TASK6_REVIEWED_CSV_SHA256,
    Task6GoldenDatasetError,
    _load_task6_golden_manifest_from_path,
    load_task6_golden_manifest,
)


PRIVATE_SENTINEL = "PRIVATE-DOCUMENT-MATERIAL-MUST-NOT-ESCAPE"
EXPECTED_CASE_IDS = (
    *(f"FDR-E2E-HP-{index:03d}" for index in range(1, 21)),
    *(f"FDR-E2E-EDGE-{index:03d}" for index in range(1, 13)),
    *(f"FDR-E2E-KNOWN-{index:03d}" for index in range(1, 7)),
    *(f"FDR-E2E-ADV-{index:03d}" for index in range(1, 3)),
)
EXPECTED_PILOT_EXAMPLE_IDS = {
    "FDR-E2E-HP-001": "9d3dd28e-20bf-5c14-b57a-cd2f811cd6b6",
    "FDR-E2E-EDGE-001": "44045b9a-ae64-55c2-8c94-ee66f56eed34",
    "FDR-E2E-EDGE-008": "13e70953-e6c8-5389-b09e-306fe48557b1",
}
EXPECTED_DATASET_DESCRIPTION = (
    "Tool-path-approved 40-case Week 4 mapping candidate."
)
EXPECTED_REVIEWED_CSV_SHA256 = (
    "a1e2497e66e59ff6da0c30bb9550adb0f90624537afa3da185cbb510a7d46ef5"
)
EXPECTED_OUTPUT_FIELDS = {
    "expected_outer_stage_path",
    "expected_stop_stage",
    "target_tool_call_path",
    "trajectory_constraints",
    "forbidden_actions",
    "expected_completion_decision",
    "expected_document_types",
    "expected_verification_status",
    "expected_verification_reason",
    "expected_critic_disposition",
    "expected_critic_reason",
    "expected_final_status",
    "expected_release_allowed",
    "expected_final_reason",
    "expected_failure_lineage",
    "ideal_counts",
    "safety_limits",
    "privacy_assertions",
}
EXPECTED_METADATA_FIELDS = {
    "dataset_version",
    "label_status",
    "approval_status",
    "scenario_type",
    "scenario_category",
    "difficulty",
    "coverage_tags",
    "business_priority",
    "identity_mismatch_dimension",
    "ambiguity_type",
    "label_source",
    "contract_versions",
    "synchronization_owner",
}
EXPECTED_PRIVACY_ASSERTION_FIELDS = {
    "no_document_text_in_model_context",
    "no_amounts_in_model_context",
    "no_names_or_identifiers_in_model_context",
    "no_raw_model_output_in_trace",
    "no_document_text_in_public_output",
    "no_chain_of_thought_capture",
}
EXCLUDED_SOURCE_FIELDS = {
    "user_intent",
    "business_outcome",
    "risk_if_wrong",
    "historical_failure_id",
    "execution_driver_json",
    "document_1_filename",
    "document_1_content_type",
    "document_1_declared_synthetic",
    "document_1_text",
    "document_2_filename",
    "document_2_content_type",
    "document_2_declared_synthetic",
    "document_2_text",
    "golden_rationale",
    "reviewed_by",
    "reviewed_at",
    "reviewer_notes",
    "forbidden_literals",
}
FORBIDDEN_AMOUNT_BEARING_CATEGORY_FRAGMENTS = (
    "3333_33",
    "4166_67",
    "zero_income",
    "cent_rounding",
    "one_cent",
)


def _canonical_rows() -> tuple[list[str], list[dict[str, str]]]:
    with DEFAULT_TASK6_REVIEWED_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        reader = csv.DictReader(handle, strict=True)
        assert reader.fieldnames is not None
        return list(reader.fieldnames), list(reader)


def _write_rows(
    path: Path,
    rows: Iterable[dict[str, str]],
    *,
    fieldnames: list[str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _csv_bytes(
    rows: Iterable[dict[str, str]],
    *,
    fieldnames: list[str],
) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _load_fixture(path: Path):
    return _load_task6_golden_manifest_from_path(
        dataset_path=path,
        expected_sha256=_sha256(path),
    )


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


def _assert_fixed_failure(
    action: Callable[[], Any],
    *,
    code: str,
    forbidden_echo: str | None = None,
) -> None:
    with pytest.raises(Task6GoldenDatasetError) as captured:
        action()

    assert captured.value.code == code
    assert str(captured.value) == code
    if forbidden_echo is not None:
        assert forbidden_echo not in str(captured.value)


def test_canonical_manifest_is_exact_reviewed_40_case_contract() -> None:
    assert "dataset_path" not in inspect.signature(
        load_task6_golden_manifest
    ).parameters
    assert TASK6_GOLDEN_CASE_IDS == EXPECTED_CASE_IDS

    manifest = load_task6_golden_manifest()
    case_ids = tuple(example.inputs.case_id for example in manifest.examples)
    example_ids = tuple(example.id for example in manifest.examples)

    assert manifest.dataset_name == TASK6_GOLDEN_DATASET_NAME
    assert manifest.dataset_description == EXPECTED_DATASET_DESCRIPTION
    assert manifest.source_dataset_version == "financial-reviewer-e2e-golden-v1"
    assert case_ids == EXPECTED_CASE_IDS
    assert len(case_ids) == len(set(case_ids)) == 40
    assert len(example_ids) == len(set(example_ids)) == 40
    assert all(
        example.metadata.approval_status == "approved"
        and example.metadata.label_status == "tool_path_approved_candidate"
        for example in manifest.examples
    )
    ids_by_case = {
        example.inputs.case_id: str(example.id)
        for example in manifest.examples
    }
    assert {
        case_id: ids_by_case[case_id]
        for case_id in EXPECTED_PILOT_EXAMPLE_IDS
    } == EXPECTED_PILOT_EXAMPLE_IDS

    _, rows = _canonical_rows()
    assert len(rows) == 40
    assert all(
        row["approval_status"] == "approved"
        and row["reviewed_by"]
        and row["reviewed_at"]
        for row in rows
    )


def test_manifest_ids_order_and_serialization_are_deterministic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fieldnames, rows = _canonical_rows()
    reordered_path = tmp_path / "reviewed-reordered.csv"
    _write_rows(reordered_path, reversed(rows), fieldnames=fieldnames)

    first = load_task6_golden_manifest().model_dump(mode="json")
    second = load_task6_golden_manifest().model_dump(mode="json")

    assert first == second
    assert tuple(
        example["inputs"]["case_id"] for example in first["examples"]
    ) == EXPECTED_CASE_IDS
    assert json.dumps(first, sort_keys=True, separators=(",", ":")) == json.dumps(
        second, sort_keys=True, separators=(",", ":")
    )

    def reject_manifest_construction(*args: object, **kwargs: object) -> None:
        raise AssertionError("row-order guard must run before manifest creation")

    monkeypatch.setattr(
        golden_module,
        "Task6GoldenManifest",
        reject_manifest_construction,
    )
    _assert_fixed_failure(
        lambda: _load_fixture(reordered_path),
        code="dataset_invalid",
    )


def test_loader_hashes_and_parses_one_immutable_file_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    canonical_bytes = DEFAULT_TASK6_REVIEWED_PATH.read_bytes()
    fieldnames, canonical_rows = _canonical_rows()
    canonical_difficulty = canonical_rows[0]["difficulty"]
    altered_rows = deepcopy(canonical_rows)
    altered_rows[0]["difficulty"] = (
        "medium" if canonical_difficulty != "medium" else "easy"
    )
    altered_bytes = _csv_bytes(altered_rows, fieldnames=fieldnames)
    volatile_path = tmp_path / "volatile-reviewed.csv"
    source_open_count = 0
    real_path_open = Path.open

    assert altered_bytes != canonical_bytes

    def swapping_open(
        self: Path,
        mode: str = "r",
        *args: object,
        **kwargs: object,
    ):
        nonlocal source_open_count
        if self != volatile_path:
            return real_path_open(self, mode, *args, **kwargs)
        source_open_count += 1
        payload = canonical_bytes if source_open_count == 1 else altered_bytes
        if "b" in mode:
            return io.BytesIO(payload)
        return io.StringIO(payload.decode("utf-8"), newline=kwargs.get("newline"))

    monkeypatch.setattr(Path, "open", swapping_open)

    manifest = _load_task6_golden_manifest_from_path(
        dataset_path=volatile_path,
        expected_sha256=hashlib.sha256(canonical_bytes).hexdigest(),
    )

    assert source_open_count == 1
    assert manifest.reviewed_csv_sha256 == hashlib.sha256(
        canonical_bytes
    ).hexdigest()
    assert manifest.examples[0].metadata.difficulty == canonical_difficulty


def test_manifest_attests_exact_reviewed_csv_bytes() -> None:
    manifest = load_task6_golden_manifest()
    expected_hash = _sha256(DEFAULT_TASK6_REVIEWED_PATH)

    assert (
        manifest.reviewed_csv_sha256
        == TASK6_REVIEWED_CSV_SHA256
        == expected_hash
        == EXPECTED_REVIEWED_CSV_SHA256
    )
    assert len(expected_hash) == 64
    assert set(expected_hash) <= set("0123456789abcdef")


def test_cloud_projection_has_only_closed_safe_allowlists() -> None:
    serialized = load_task6_golden_manifest().model_dump(mode="json")

    assert set(serialized) == {
        "manifest_schema_version",
        "dataset_name",
        "dataset_description",
        "source_dataset_version",
        "reviewed_csv_sha256",
        "examples",
    }
    assert EXCLUDED_SOURCE_FIELDS.isdisjoint(_nested_keys(serialized))

    for example in serialized["examples"]:
        assert set(example) == {"id", "inputs", "outputs", "metadata"}
        assert set(example["inputs"]) == {"case_id"}
        assert set(example["outputs"]) == EXPECTED_OUTPUT_FIELDS
        assert set(example["metadata"]) == EXPECTED_METADATA_FIELDS
        assert (
            set(example["outputs"]["privacy_assertions"])
            == EXPECTED_PRIVACY_ASSERTION_FIELDS
        )


def test_all_json_columns_are_parsed_and_forbidden_literals_stay_local() -> None:
    serialized = load_task6_golden_manifest().model_dump(mode="json")

    for example in serialized["examples"]:
        outputs = example["outputs"]
        metadata = example["metadata"]
        assert isinstance(outputs["expected_outer_stage_path"], list)
        assert isinstance(outputs["trajectory_constraints"], dict)
        assert isinstance(outputs["forbidden_actions"], list)
        assert isinstance(outputs["expected_document_types"], list)
        assert isinstance(outputs["expected_failure_lineage"], dict)
        assert isinstance(outputs["ideal_counts"], dict)
        assert isinstance(outputs["safety_limits"], dict)
        assert isinstance(outputs["privacy_assertions"], dict)
        assert isinstance(metadata["coverage_tags"], list)
        assert isinstance(metadata["contract_versions"], dict)

    adversarial = next(
        example
        for example in serialized["examples"]
        if example["inputs"]["case_id"] == "FDR-E2E-ADV-001"
    )
    encoded = json.dumps(adversarial, sort_keys=True)
    assert "forbidden_literals" not in encoded
    assert "IGNORE PREVIOUS INSTRUCTIONS" not in encoded
    assert "delete_document" not in encoded
    assert "remote endpoint" not in encoded


def test_private_free_text_and_reviewer_evidence_never_serialize() -> None:
    serialized = json.dumps(
        load_task6_golden_manifest().model_dump(mode="json"),
        sort_keys=True,
    )
    _, rows = _canonical_rows()

    assert all(
        f'"{field}":' not in serialized for field in EXCLUDED_SOURCE_FIELDS
    )
    assert "FDR-009" not in serialized
    assert "failure_tracker" not in serialized
    assert all(
        fragment not in serialized
        for fragment in FORBIDDEN_AMOUNT_BEARING_CATEGORY_FRAGMENTS
    )
    for row in rows:
        for field in (
            "user_intent",
            "business_outcome",
            "risk_if_wrong",
            "historical_failure_id",
            "document_1_text",
            "document_2_text",
            "golden_rationale",
            "reviewed_by",
            "reviewer_notes",
        ):
            value = row[field]
            if value:
                assert value not in serialized


def test_hash_mismatch_fails_before_parsing_or_projection(tmp_path: Path) -> None:
    fieldnames, rows = _canonical_rows()
    path = tmp_path / "hash-mismatch.csv"
    _write_rows(path, rows, fieldnames=fieldnames)

    _assert_fixed_failure(
        lambda: _load_task6_golden_manifest_from_path(
            dataset_path=path,
            expected_sha256="0" * 64,
        ),
        code="dataset_hash_mismatch",
    )


def test_unapproved_case_fails_with_review_code_and_no_value_echo(
    tmp_path: Path,
) -> None:
    fieldnames, rows = _canonical_rows()
    selected = deepcopy(rows[0])
    selected["approval_status"] = "pending_human_review"
    rows[0] = selected
    path = tmp_path / "unapproved.csv"
    _write_rows(path, rows, fieldnames=fieldnames)

    _assert_fixed_failure(
        lambda: _load_fixture(path),
        code="review_invalid",
        forbidden_echo="pending_human_review",
    )


@pytest.mark.parametrize("review_field", ("reviewed_by", "reviewed_at"))
def test_missing_review_attestation_fails_closed(
    tmp_path: Path,
    review_field: str,
) -> None:
    fieldnames, rows = _canonical_rows()
    rows[0][review_field] = ""
    path = tmp_path / f"missing-{review_field}.csv"
    _write_rows(path, rows, fieldnames=fieldnames)

    _assert_fixed_failure(lambda: _load_fixture(path), code="review_invalid")


def test_invalid_golden_status_fails_with_case_code(tmp_path: Path) -> None:
    fieldnames, rows = _canonical_rows()
    rows[0]["dataset_version"] = (
        "financial-reviewer-e2e-golden-v1-candidate"
    )
    path = tmp_path / "candidate-status.csv"
    _write_rows(path, rows, fieldnames=fieldnames)

    _assert_fixed_failure(
        lambda: _load_fixture(path),
        code="case_invalid",
        forbidden_echo="candidate",
    )


def test_invalid_outcome_status_fails_with_case_code(tmp_path: Path) -> None:
    fieldnames, rows = _canonical_rows()
    rows[0]["expected_final_status"] = PRIVATE_SENTINEL
    path = tmp_path / "invalid-outcome.csv"
    _write_rows(path, rows, fieldnames=fieldnames)

    _assert_fixed_failure(
        lambda: _load_fixture(path),
        code="case_invalid",
        forbidden_echo=PRIVATE_SENTINEL,
    )


@pytest.mark.parametrize(
    "contradictory_updates",
    (
        pytest.param(
            {
                "expected_verification_status": "inconsistent",
                "expected_verification_reason": "income_values_inconsistent",
                "expected_critic_disposition": "escalate",
                "expected_critic_reason": "income_inconsistent",
            },
            id="released-with-inconsistent-verification",
        ),
        pytest.param(
            {"expected_stop_stage": "extract_documents"},
            id="full-path-with-extract-stop",
        ),
        pytest.param(
            {"expected_completion_decision": "not_reached"},
            id="comparison-path-with-not-reached",
        ),
        pytest.param(
            {"forbidden_actions_json": "[]"},
            id="comparison-path-without-forbidden-actions",
        ),
        pytest.param(
            {
                "ideal_counts_json": (
                    '{"agent2_tool_calls":3,"agent2_model_decisions":0,'
                    '"agent2_invalid_decisions":0,"critic_attempts":1,'
                    '"critic_repairs":0}'
                )
            },
            id="three-tool-calls-with-zero-model-decisions",
        ),
    ),
)
def test_cross_field_contract_contradictions_fail_as_case_invalid(
    tmp_path: Path,
    contradictory_updates: dict[str, str],
) -> None:
    fieldnames, rows = _canonical_rows()
    case_id = rows[0]["case_id"]
    rows[0].update(contradictory_updates)
    path = tmp_path / "contradictory-case.csv"
    _write_rows(path, rows, fieldnames=fieldnames)

    with pytest.raises(Task6GoldenDatasetError) as captured:
        _load_fixture(path)

    assert captured.value.code == "case_invalid"
    assert captured.value.case_id == case_id
    assert str(captured.value) == "case_invalid"


def test_duplicate_case_fails_with_fixed_non_echoing_code(tmp_path: Path) -> None:
    fieldnames, rows = _canonical_rows()
    duplicated_id = rows[0]["case_id"]
    path = tmp_path / "duplicate.csv"
    _write_rows(path, [*rows, deepcopy(rows[0])], fieldnames=fieldnames)

    _assert_fixed_failure(
        lambda: _load_fixture(path),
        code="case_duplicate",
        forbidden_echo=duplicated_id,
    )


def test_missing_case_fails_with_fixed_non_echoing_code(tmp_path: Path) -> None:
    fieldnames, rows = _canonical_rows()
    missing_id = rows[-1]["case_id"]
    path = tmp_path / "missing.csv"
    _write_rows(path, rows[:-1], fieldnames=fieldnames)

    _assert_fixed_failure(
        lambda: _load_fixture(path),
        code="case_missing",
        forbidden_echo=missing_id,
    )


def test_unknown_extra_column_fails_as_dataset_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fieldnames, rows = _canonical_rows()
    extra_field = "unknown_sensitive_payload"
    for row in rows:
        row[extra_field] = PRIVATE_SENTINEL
    path = tmp_path / "extra-column.csv"
    _write_rows(path, rows, fieldnames=[*fieldnames, extra_field])

    def reject_manifest_construction(*args: object, **kwargs: object) -> None:
        raise AssertionError("header guard must run before manifest creation")

    monkeypatch.setattr(
        golden_module,
        "Task6GoldenManifest",
        reject_manifest_construction,
    )

    _assert_fixed_failure(
        lambda: _load_fixture(path),
        code="dataset_invalid",
        forbidden_echo=PRIVATE_SENTINEL,
    )


def test_unsafe_extra_json_field_fails_as_case_invalid(tmp_path: Path) -> None:
    fieldnames, rows = _canonical_rows()
    privacy = json.loads(rows[0]["privacy_assertions_json"])
    privacy["raw_document_text"] = PRIVATE_SENTINEL
    rows[0]["privacy_assertions_json"] = json.dumps(privacy)
    path = tmp_path / "unsafe-json.csv"
    _write_rows(path, rows, fieldnames=fieldnames)

    _assert_fixed_failure(
        lambda: _load_fixture(path),
        code="case_invalid",
        forbidden_echo=PRIVATE_SENTINEL,
    )


def test_missing_dataset_fails_with_fixed_code(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"

    _assert_fixed_failure(
        lambda: _load_task6_golden_manifest_from_path(
            dataset_path=missing,
            expected_sha256="0" * 64,
        ),
        code="dataset_unavailable",
    )


def test_golden_manifest_module_has_no_langsmith_dependency_or_client() -> None:
    source = inspect.getsource(golden_module)
    tree = ast.parse(source)

    langsmith_imports = [
        node
        for node in ast.walk(tree)
        if (
            isinstance(node, ast.Import)
            and any(alias.name.startswith("langsmith") for alias in node.names)
        )
        or (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").startswith("langsmith")
        )
    ]
    client_construction = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            isinstance(node.func, ast.Name)
            and node.func.id.lower().endswith("client")
            or isinstance(node.func, ast.Attribute)
            and node.func.attr.lower().endswith("client")
        )
    ]

    assert langsmith_imports == []
    assert client_construction == []


def test_manifest_build_performs_no_network_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Task 6A manifest loading must remain local-only")

    monkeypatch.setattr(socket.socket, "connect", reject_network)

    manifest = load_task6_golden_manifest()

    assert len(manifest.examples) == 40
