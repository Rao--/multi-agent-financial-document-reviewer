from pathlib import Path

import pytest
from langchain_core.globals import set_debug, set_verbose

from financial_reviewer.foundation.intake import DocumentSubmission


@pytest.fixture(autouse=True)
def disable_ambient_cloud_tracing(monkeypatch: pytest.MonkeyPatch):
    for name in (
        "LANGSMITH_API_KEY",
        "LANGSMITH_WORKSPACE_ID",
        "LANGSMITH_ENDPOINT",
        "LANGSMITH_TRACING",
        "LANGSMITH_TRACING_V2",
        "LANGSMITH_RUNS_ENDPOINTS",
        "LANGCHAIN_RUNS_ENDPOINTS",
        "LANGSMITH_PROJECT",
        "LANGSMITH_TRACING_MODE",
        "LANGSMITH_OTEL_ENABLED",
        "LANGSMITH_TRACING_SAMPLING_RATE",
        "LANGSMITH_USE_PYO3_CLIENT",
        "LANGSMITH_FAILED_TRACES_DIR",
        "LANGSMITH_FAILED_TRACES_MAX_MB",
        "LANGCHAIN_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_API_KEY",
        "LANGCHAIN_WORKSPACE_ID",
        "LANGCHAIN_TRACING_SAMPLING_RATE",
        "LANGCHAIN_USE_PYO3_CLIENT",
        "LANGCHAIN_PROJECT",
        "LANGCHAIN_ENDPOINT",
        "LANGCHAIN_HANDLER",
        "LANGCHAIN_DEBUG",
        "LANGCHAIN_VERBOSE",
    ):
        monkeypatch.delenv(name, raising=False)
    set_debug(False)
    set_verbose(False)
    yield
    set_debug(False)
    set_verbose(False)


@pytest.fixture(autouse=True)
def default_inference_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests run on the loopback Ollama provider unless a test selects another."""

    monkeypatch.setenv("FINANCIAL_REVIEWER_MODEL_PROVIDER", "ollama")


@pytest.fixture(autouse=True)
def local_storage_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's S3 settings must never make a test upload."""

    for name in (
        "FINANCIAL_REVIEWER_STORAGE_BACKEND",
        "FINANCIAL_REVIEWER_DOCUMENTS_BUCKET",
        "FINANCIAL_REVIEWER_AUDIT_BUCKET",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def synthetic_pay_stub_text() -> str:
    return (
        Path(__file__).parent / "fixtures" / "synthetic_pay_stub.txt"
    ).read_text(encoding="utf-8")


@pytest.fixture
def synthetic_w2_text() -> str:
    """Load the synthetic W-2 fixture used by deterministic extraction tests."""

    return (Path(__file__).parent / "fixtures" / "synthetic_w2.txt").read_text(
        encoding="utf-8"
    )


@pytest.fixture
def synthetic_bank_statement_text() -> str:
    """Load the synthetic bank-statement fixture used by extraction tests."""

    return (
        Path(__file__).parent / "fixtures" / "synthetic_bank_statement.txt"
    ).read_text(encoding="utf-8")


@pytest.fixture
def synthetic_submission(synthetic_pay_stub_text: str) -> DocumentSubmission:
    return DocumentSubmission(
        filename="synthetic_pay_stub.txt",
        content_type="text/plain",
        content=synthetic_pay_stub_text.encode("utf-8"),
        declared_synthetic=True,
    )
