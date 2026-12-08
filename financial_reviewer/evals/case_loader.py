"""Load the single local candidate case authorized for the Task 2 trace smoke.

Document text never leaves the returned ``IncomeReviewBundle``. This module
does not read expected labels, golden rationale, reviewer notes, or any other
candidate-dataset field that could accidentally become LangSmith metadata.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from financial_reviewer.foundation.intake import DocumentSubmission
from financial_reviewer.orchestration.income_review import IncomeReviewBundle


TASK2_CASE_ID: Final[str] = "FDR-E2E-HP-001"
TASK2_CANDIDATE_DATASET_VERSION: Final[str] = (
    "financial-reviewer-e2e-golden-v1-candidate"
)
DEFAULT_TASK2_CANDIDATE_PATH: Final[Path] = (
    Path(__file__).resolve().parents[2]
    / "evals"
    / "datasets"
    / "financial_reviewer_e2e_golden_candidate_v1.csv"
)

Task2CaseLoadFailureCode = Literal[
    "case_not_allowed",
    "case_missing",
    "case_duplicate",
    "case_invalid",
]

_REQUIRED_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "case_id",
        "dataset_version",
        "approval_status",
        "document_1_filename",
        "document_1_content_type",
        "document_1_declared_synthetic",
        "document_1_text",
        "document_2_filename",
        "document_2_content_type",
        "document_2_declared_synthetic",
        "document_2_text",
    }
)
_TASK2_DOCUMENT_CONTRACT: Final[tuple[tuple[str, str], ...]] = (
    (
        "synthetic_fdr-e2e-hp-001_pay_stub.txt",
        "5b817c92b707df760e6294b9eff5c061ad54637c0035be503119cce08fa6332f",
    ),
    (
        "synthetic_fdr-e2e-hp-001_w2.txt",
        "acd273ebb5e1eddcd45d5ea69ecd04bf7a2e9c1cc06ad8a6970ab6bc882ebf43",
    ),
)
_TASK2_EXPORT_MARKER: Final[object] = object()


class _Task2ExportPermit:
    """Opaque capability issued only after the canonical case is hash-attested."""

    __slots__ = ("_case_id", "_document_contract", "_factory_marker")

    def __init__(self, factory_marker: object) -> None:
        if factory_marker is not _TASK2_EXPORT_MARKER:
            raise Task2CaseLoadError("case_not_allowed")
        self._case_id = TASK2_CASE_ID
        self._document_contract = _TASK2_DOCUMENT_CONTRACT
        self._factory_marker = factory_marker

    def _attests_canonical_case(self, factory_marker: object) -> bool:
        return (
            factory_marker is _TASK2_EXPORT_MARKER
            and self._factory_marker is _TASK2_EXPORT_MARKER
            and self._case_id == TASK2_CASE_ID
            and self._document_contract == _TASK2_DOCUMENT_CONTRACT
        )


_TASK2_EXPORT_ATTESTATION = _Task2ExportPermit._attests_canonical_case


def _is_task2_export_permit(value: object) -> bool:
    """Re-attest the private capability without exposing its marker."""

    return (
        type(value) is _Task2ExportPermit
        and type(value)._attests_canonical_case is _TASK2_EXPORT_ATTESTATION
        and not hasattr(value, "__dict__")
        and value._attests_canonical_case(_TASK2_EXPORT_MARKER)
    )


class Task2CaseLoadError(RuntimeError):
    """A fixed-code local dataset failure that never renders a CSV value."""

    def __init__(self, code: Task2CaseLoadFailureCode) -> None:
        self.code = code
        super().__init__(code)


class Task2EvaluationCase(BaseModel):
    """The one synthetic bundle allowed to reach the Task 2 reviewer."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        revalidate_instances="always",
    )

    case_id: Literal["FDR-E2E-HP-001"] = TASK2_CASE_ID
    dataset_version: Literal[
        "financial-reviewer-e2e-golden-v1-candidate"
    ] = TASK2_CANDIDATE_DATASET_VERSION
    label_status: Literal["candidate_not_golden"] = "candidate_not_golden"
    bundle: IncomeReviewBundle = Field(repr=False)
    _trace_export_permit: object | None = PrivateAttr(default=None)

    @property
    def trace_export_permit(self) -> object:
        """Return the non-serializable capability held by the canonical loader."""

        if not _is_task2_export_permit(self._trace_export_permit):
            raise Task2CaseLoadError("case_not_allowed")
        return self._trace_export_permit


def _submission_from_row(
    row: dict[str, str],
    *,
    prefix: Literal["document_1", "document_2"],
) -> DocumentSubmission:
    """Build one strict synthetic submission from only its local input fields."""

    if row[f"{prefix}_content_type"] != "text/plain":
        raise Task2CaseLoadError("case_invalid")
    if row[f"{prefix}_declared_synthetic"] != "true":
        raise Task2CaseLoadError("case_invalid")
    text = row[f"{prefix}_text"]
    if not text:
        raise Task2CaseLoadError("case_invalid")
    try:
        return DocumentSubmission(
            filename=row[f"{prefix}_filename"],
            content_type="text/plain",
            content=text.encode("utf-8"),
            declared_synthetic=True,
        )
    except (TypeError, ValueError, ValidationError):
        raise Task2CaseLoadError("case_invalid") from None


def _load_task2_case_from_path(
    case_id: str = TASK2_CASE_ID,
    *,
    dataset_path: Path,
) -> Task2EvaluationCase:
    """Test seam for parsing one explicit local candidate path."""

    if case_id != TASK2_CASE_ID:
        raise Task2CaseLoadError("case_not_allowed")
    try:
        with dataset_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if (
                reader.fieldnames is None
                or len(reader.fieldnames) != len(set(reader.fieldnames))
                or not _REQUIRED_COLUMNS.issubset(reader.fieldnames)
            ):
                raise Task2CaseLoadError("case_invalid")
            matches = [row for row in reader if row.get("case_id") == TASK2_CASE_ID]
    except Task2CaseLoadError:
        raise
    except (OSError, UnicodeError, csv.Error):
        raise Task2CaseLoadError("case_invalid") from None

    if not matches:
        raise Task2CaseLoadError("case_missing")
    if len(matches) != 1:
        raise Task2CaseLoadError("case_duplicate")

    row = matches[0]
    try:
        if row["dataset_version"] != TASK2_CANDIDATE_DATASET_VERSION:
            raise Task2CaseLoadError("case_invalid")
        if row["approval_status"] != "pending_human_review":
            raise Task2CaseLoadError("case_invalid")
        first = _submission_from_row(row, prefix="document_1")
        second = _submission_from_row(row, prefix="document_2")
        observed_contract = tuple(
            (document.filename, hashlib.sha256(document.content).hexdigest())
            for document in (first, second)
        )
        if observed_contract != _TASK2_DOCUMENT_CONTRACT:
            raise Task2CaseLoadError("case_invalid")
        return Task2EvaluationCase(
            bundle=IncomeReviewBundle(documents=(first, second))
        )
    except Task2CaseLoadError:
        raise
    except (KeyError, TypeError, ValueError, ValidationError):
        raise Task2CaseLoadError("case_invalid") from None


def load_task2_case(
    case_id: str = TASK2_CASE_ID,
) -> Task2EvaluationCase:
    """Resolve the fixed case only from the repository-owned candidate file."""

    evaluation_case = _load_task2_case_from_path(
        case_id,
        dataset_path=DEFAULT_TASK2_CANDIDATE_PATH,
    )
    evaluation_case._trace_export_permit = _Task2ExportPermit(
        _TASK2_EXPORT_MARKER
    )
    return evaluation_case


__all__ = [
    "DEFAULT_TASK2_CANDIDATE_PATH",
    "TASK2_CANDIDATE_DATASET_VERSION",
    "TASK2_CASE_ID",
    "Task2CaseLoadError",
    "Task2EvaluationCase",
    "load_task2_case",
]
