"""Contract tests for the deterministic Agent 1 → Agent 2 handoff."""

from __future__ import annotations

import traceback
from decimal import Decimal

import pytest

from financial_reviewer.agents.agent1_extraction import (
    classify_document,
    enforce_evidence_guard,
    extract_bank_statement_deterministically,
    extract_pay_stub_deterministically,
    extract_tax_form_deterministically,
)
from financial_reviewer.agents.agent2_verification import (
    IncomeBasis,
    IncomePeriod,
)
from financial_reviewer.foundation.handoffs import (
    CrossDocumentIdentityGate,
    IdentityGateError,
    IdentityGateFailureCode,
    IdentityGateResult,
    IdentityGateStatus,
    IdentityMismatchDimension,
    VerificationHandoffError,
    VerificationHandoffFailureCode,
    VerificationInputAssembler,
)
from financial_reviewer.foundation.schemas import (
    DocumentType,
    SupportedStringField,
    UnsupportedField,
    UnsupportedReason,
    ValidatedExtraction,
)
from financial_reviewer.local.observability import new_opaque_document_id


def _guarded(document_text: str, extractor):
    """Produce the same evidence-attested Agent 1 artifact used by the workflow."""

    _, classification = classify_document(document_text)
    assert classification is not None
    extraction = extractor(
        document_id=new_opaque_document_id(),
        document_text=document_text,
        classification=classification,
    )
    return enforce_evidence_guard(extraction, document_text)


def _with_identity_value(
    extraction: ValidatedExtraction,
    field_name: str,
    value: str,
) -> ValidatedExtraction:
    """Create a schema-valid identity variant while retaining safe provenance."""

    current = getattr(extraction.fields, field_name)
    assert isinstance(current, SupportedStringField)
    replacement = SupportedStringField(
        status="supported",
        value=value,
        provenance=current.provenance,
    )
    fields = extraction.fields.model_copy(update={field_name: replacement})
    return extraction.model_copy(update={"fields": fields})


def _identity_pair(
    synthetic_pay_stub_text: str,
    synthetic_w2_text: str,
) -> tuple[ValidatedExtraction, ValidatedExtraction]:
    """Build the guarded pay-stub/W-2 pair consumed by the identity gate."""

    return (
        _guarded(synthetic_pay_stub_text, extract_pay_stub_deterministically),
        _guarded(synthetic_w2_text, extract_tax_form_deterministically),
    )


def test_identity_gate_matches_nfc_nfd_and_outer_whitespace(
    synthetic_pay_stub_text: str,
    synthetic_w2_text: str,
) -> None:
    """Only canonical composition and surrounding whitespace are normalized."""

    pay_stub, tax_form = _identity_pair(synthetic_pay_stub_text, synthetic_w2_text)
    pay_stub = _with_identity_value(
        pay_stub,
        "employee_name",
        "  SYNTH\u00c9TIC PERSON  ",
    )
    tax_form = _with_identity_value(
        tax_form,
        "employee_name",
        "SYNTH\u0045\u0301TIC PERSON",
    )

    result = CrossDocumentIdentityGate.evaluate((pay_stub, tax_form))

    assert result == IdentityGateResult(status=IdentityGateStatus.MATCHED)


@pytest.mark.parametrize(
    ("field_name", "replacement", "expected_dimension"),
    [
        (
            "employee_name",
            "synthetic person alpha",
            IdentityMismatchDimension.EMPLOYEE,
        ),
        (
            "employer_name",
            "SYNTHETIC LABS, LLC",
            IdentityMismatchDimension.EMPLOYER_NAME,
        ),
        (
            "employer_ein",
            "000000001",
            IdentityMismatchDimension.EMPLOYER_EIN,
        ),
        (
            "employee_name",
            "SYNTHETIC  PERSON ALPHA",
            IdentityMismatchDimension.EMPLOYEE,
        ),
        (
            "employer_name",
            "\uff33YNTHETIC LABS LLC",
            IdentityMismatchDimension.EMPLOYER_NAME,
        ),
    ],
    ids=(
        "case",
        "punctuation",
        "ein-format",
        "internal-whitespace",
        "nfkc-only",
    ),
)
def test_identity_gate_preserves_unapproved_representation_differences(
    synthetic_pay_stub_text: str,
    synthetic_w2_text: str,
    field_name: str,
    replacement: str,
    expected_dimension: IdentityMismatchDimension,
) -> None:
    """Case, punctuation, spacing, compatibility, and EIN formats stay literal."""

    pay_stub, tax_form = _identity_pair(synthetic_pay_stub_text, synthetic_w2_text)
    tax_form = _with_identity_value(tax_form, field_name, replacement)

    result = CrossDocumentIdentityGate.evaluate((pay_stub, tax_form))

    assert result.status is IdentityGateStatus.MISMATCHED
    assert result.mismatch_dimension is expected_dimension


def test_identity_gate_reports_multiple_without_exposing_values(
    synthetic_pay_stub_text: str,
    synthetic_w2_text: str,
) -> None:
    """More than one differing field collapses to one safe categorical result."""

    pay_stub, tax_form = _identity_pair(synthetic_pay_stub_text, synthetic_w2_text)
    tax_form = _with_identity_value(
        tax_form,
        "employee_name",
        "SYNTHETIC PERSON BETA",
    )
    tax_form = _with_identity_value(tax_form, "employer_ein", "00-0000002")

    result = CrossDocumentIdentityGate.evaluate((pay_stub, tax_form))

    assert result == IdentityGateResult(
        status=IdentityGateStatus.MISMATCHED,
        mismatch_dimension=IdentityMismatchDimension.MULTIPLE,
    )
    rendered = result.model_dump_json()
    assert "SYNTHETIC PERSON BETA" not in rendered
    assert "00-0000002" not in rendered


def test_identity_gate_is_order_independent_and_ignores_year(
    synthetic_pay_stub_text: str,
    synthetic_w2_text: str,
) -> None:
    """Document ordering and income-period year remain outside identity policy."""

    pay_stub = _guarded(
        synthetic_pay_stub_text.replace("Pay Period Year: 2025", "Pay Period Year: 2026"),
        extract_pay_stub_deterministically,
    )
    tax_form = _guarded(
        synthetic_w2_text.replace("Tax Year: 2025", "Tax Year: 2024"),
        extract_tax_form_deterministically,
    )

    result = CrossDocumentIdentityGate.evaluate((tax_form, pay_stub))

    assert result.status is IdentityGateStatus.MATCHED
    assert result.mismatch_dimension is None


def test_identity_gate_defers_unsupported_pair_to_existing_handoff(
    synthetic_pay_stub_text: str,
    synthetic_bank_statement_text: str,
) -> None:
    """The identity gate does not absorb document-combination policy ownership."""

    pay_stub = _guarded(synthetic_pay_stub_text, extract_pay_stub_deterministically)
    bank_statement = _guarded(
        synthetic_bank_statement_text,
        extract_bank_statement_deterministically,
    )

    result = CrossDocumentIdentityGate.evaluate((pay_stub, bank_statement))

    assert result == IdentityGateResult(status=IdentityGateStatus.NOT_APPLICABLE)


def test_identity_gate_rejects_invalid_supported_identity_with_safe_code(
    synthetic_pay_stub_text: str,
    synthetic_w2_text: str,
) -> None:
    """Unsupported identity evidence cannot be interpreted as a mismatch or match."""

    pay_stub, tax_form = _identity_pair(synthetic_pay_stub_text, synthetic_w2_text)
    fields = pay_stub.fields.model_copy(
        update={
            "employee_name": UnsupportedField(
                status="unsupported",
                reason=UnsupportedReason.NOT_PRESENT,
            )
        }
    )
    invalid = pay_stub.model_copy(update={"fields": fields})

    with pytest.raises(IdentityGateError) as captured:
        CrossDocumentIdentityGate.evaluate((invalid, tax_form))

    assert captured.value.code is IdentityGateFailureCode.INVALID_IDENTITY_EVIDENCE
    rendered = "".join(traceback.format_exception(captured.value))
    assert "SYNTHETIC PERSON ALPHA" not in rendered
    assert "SYNTHETIC LABS LLC" not in rendered
    assert "00-0000001" not in rendered


def test_assembler_builds_ordered_paystub_w2_request_from_guarded_evidence(
    synthetic_pay_stub_text: str,
    synthetic_w2_text: str,
) -> None:
    """Input order cannot change Agent 2's pay-stub-then-W-2 contract."""

    pay_stub = _guarded(synthetic_pay_stub_text, extract_pay_stub_deterministically)
    tax_form = _guarded(synthetic_w2_text, extract_tax_form_deterministically)

    request = VerificationInputAssembler.assemble((tax_form, pay_stub))

    pay_stub_evidence, w2_evidence = request.evidence
    assert pay_stub_evidence.document_type is DocumentType.PAY_STUB
    assert pay_stub_evidence.document_ref == pay_stub.document_id
    assert pay_stub_evidence.amount == Decimal("6250.00")
    assert pay_stub_evidence.period is IncomePeriod.MONTHLY
    assert pay_stub_evidence.income_basis is IncomeBasis.GROSS
    assert pay_stub_evidence.calendar_year == 2025
    assert pay_stub_evidence.provenance == pay_stub.fields.monthly_income.provenance

    assert w2_evidence.document_type is DocumentType.TAX_FORM
    assert w2_evidence.document_ref == tax_form.document_id
    assert w2_evidence.amount == Decimal("75000.00")
    assert w2_evidence.period is IncomePeriod.ANNUAL
    assert w2_evidence.income_basis is IncomeBasis.GROSS
    assert w2_evidence.calendar_year == 2025
    assert w2_evidence.provenance == tax_form.fields.annual_wages.provenance

    assert pay_stub_evidence.evidence_ref != w2_evidence.evidence_ref
    assert pay_stub_evidence.evidence_ref.startswith("evidence_")
    assert w2_evidence.evidence_ref.startswith("evidence_")
    for evidence in request.evidence:
        assert evidence.document_ref not in evidence.evidence_ref


def test_assembler_preserves_independent_years_for_agent2_comparison(
    synthetic_pay_stub_text: str,
    synthetic_w2_text: str,
) -> None:
    """The handoff must not copy one document's year onto the other."""

    pay_stub = _guarded(synthetic_pay_stub_text, extract_pay_stub_deterministically)
    older_w2 = synthetic_w2_text.replace("Tax Year: 2025", "Tax Year: 2024")
    tax_form = _guarded(older_w2, extract_tax_form_deterministically)

    request = VerificationInputAssembler.assemble((pay_stub, tax_form))

    assert request.evidence[0].calendar_year == 2025
    assert request.evidence[1].calendar_year == 2024


def test_assembler_rejects_bank_statement_before_agent2(
    synthetic_pay_stub_text: str,
    synthetic_bank_statement_text: str,
) -> None:
    """A deposit total is not silently relabeled as verified payroll income."""

    pay_stub = _guarded(synthetic_pay_stub_text, extract_pay_stub_deterministically)
    bank_statement = _guarded(
        synthetic_bank_statement_text,
        extract_bank_statement_deterministically,
    )

    with pytest.raises(VerificationHandoffError) as captured:
        VerificationInputAssembler.assemble((pay_stub, bank_statement))

    assert captured.value.code is (
        VerificationHandoffFailureCode.UNSUPPORTED_DOCUMENT_COMBINATION
    )
    rendered = "".join(traceback.format_exception(captured.value))
    assert synthetic_bank_statement_text not in rendered
    assert "SYN-ACCT-0001" not in rendered
    assert "$6,250.00" not in rendered


def test_assembler_rejects_unguarded_extraction(
    synthetic_pay_stub_text: str,
    synthetic_w2_text: str,
) -> None:
    """Schema-valid extraction cannot bypass the Agent 1 evidence guard."""

    _, classification = classify_document(synthetic_pay_stub_text)
    assert classification is not None
    unguarded_pay_stub = extract_pay_stub_deterministically(
        document_id=new_opaque_document_id(),
        document_text=synthetic_pay_stub_text,
        classification=classification,
    )
    tax_form = _guarded(synthetic_w2_text, extract_tax_form_deterministically)

    with pytest.raises(VerificationHandoffError) as captured:
        VerificationInputAssembler.assemble((unguarded_pay_stub, tax_form))

    assert captured.value.code is VerificationHandoffFailureCode.UNGUARDED_EXTRACTION


def test_assembler_rejects_unsupported_required_income_field(
    synthetic_pay_stub_text: str,
    synthetic_w2_text: str,
) -> None:
    """A guarded-looking constructed object cannot forward absent income."""

    pay_stub = _guarded(synthetic_pay_stub_text, extract_pay_stub_deterministically)
    tax_form = _guarded(synthetic_w2_text, extract_tax_form_deterministically)
    unsupported_fields = pay_stub.fields.model_copy(
        update={
            "monthly_income": UnsupportedField(
                status="unsupported",
                reason=UnsupportedReason.NOT_PRESENT,
            )
        }
    )
    constructed = pay_stub.model_copy(update={"fields": unsupported_fields})

    with pytest.raises(VerificationHandoffError) as captured:
        VerificationInputAssembler.assemble((constructed, tax_form))

    assert captured.value.code is (
        VerificationHandoffFailureCode.REQUIRED_INCOME_EVIDENCE_INVALID
    )


@pytest.mark.parametrize("extractions", [(), (object(), object())])
def test_assembler_rejects_invalid_boundary_input(extractions: tuple[object, ...]) -> None:
    """Invalid count or object shape fails with a sanitized boundary code."""

    with pytest.raises(VerificationHandoffError) as captured:
        VerificationInputAssembler.assemble(extractions)  # type: ignore[arg-type]

    expected = (
        VerificationHandoffFailureCode.INVALID_EXTRACTION_COUNT
        if len(extractions) != 2
        else VerificationHandoffFailureCode.INVALID_INPUT
    )
    assert captured.value.code is expected
