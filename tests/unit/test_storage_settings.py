"""Tests for selecting where finished runs are stored."""

from __future__ import annotations

from pathlib import Path

import pytest

from financial_reviewer.foundation.config import (
    LocalStorageSettings,
    S3StorageSettings,
    UnsafeRuntimeConfigurationError,
    load_storage_settings,
)
from financial_reviewer.orchestration.income_review import IncomeReviewOrchestrator

S3 = {
    "FINANCIAL_REVIEWER_STORAGE_BACKEND": "s3",
    "FINANCIAL_REVIEWER_DOCUMENTS_BUCKET": "documents-test",
    "FINANCIAL_REVIEWER_AUDIT_BUCKET": "audit-test",
}


def test_storage_defaults_to_local() -> None:
    assert load_storage_settings({}) == LocalStorageSettings()


def test_s3_needs_both_bucket_names() -> None:
    assert load_storage_settings(S3) == S3StorageSettings(
        documents_bucket="documents-test", audit_bucket="audit-test"
    )


@pytest.mark.parametrize(
    "environment",
    [
        {"FINANCIAL_REVIEWER_STORAGE_BACKEND": "gcs"},
        {"FINANCIAL_REVIEWER_STORAGE_BACKEND": "s3"},
        {**S3, "FINANCIAL_REVIEWER_AUDIT_BUCKET": "documents-test"},
        {**S3, "FINANCIAL_REVIEWER_AUDIT_BUCKET": "Not A Bucket"},
        {"FINANCIAL_REVIEWER_AUDIT_BUCKET": "audit-test"},
    ],
)
def test_inconsistent_storage_settings_fail_closed(environment) -> None:
    with pytest.raises(UnsafeRuntimeConfigurationError):
        load_storage_settings(environment)


def test_orchestrator_follows_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert IncomeReviewOrchestrator.local(tmp_path / "default")._uploader is None
    for name, value in S3.items():
        monkeypatch.setenv(name, value)

    assert IncomeReviewOrchestrator.local(tmp_path / "s3")._uploader is not None
    forced_local = IncomeReviewOrchestrator.local(
        tmp_path / "forced", storage=LocalStorageSettings()
    )
    assert forced_local._uploader is None


@pytest.mark.parametrize(
    "runner",
    [
        "financial_reviewer/evals/golden_target.py",
        "financial_reviewer/evals/run_one_case.py",
        "financial_reviewer/evals/pilot_target.py",
        "evals/week6/provider.py",
    ],
)
def test_every_evaluation_runner_forces_local_storage(runner: str) -> None:
    source = (Path(__file__).parents[2] / runner).read_text(encoding="utf-8")

    assert source.count("IncomeReviewOrchestrator.local(") == 1
    assert "storage=LocalStorageSettings()" in source
