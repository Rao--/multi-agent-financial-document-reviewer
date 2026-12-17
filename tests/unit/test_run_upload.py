"""Offline tests for uploading one run to S3; no network or AWS account."""

from __future__ import annotations

import io
from pathlib import Path

import botocore.session
import pytest
from botocore.stub import ANY, Stubber

from financial_reviewer.local.observability import (
    LocalJsonlAuditStore,
    SafeEventMetadata,
    new_correlation_id,
    new_idempotency_key,
)
from financial_reviewer.local.run_upload import (
    RunUploadError,
    S3RunUploader,
    new_run_id,
)

DOCUMENT_NAME = f"doc_{'a' * 32}.txt"


def _client():
    return botocore.session.get_session().create_client(
        "s3",
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    )


def _uploader(client) -> S3RunUploader:
    return S3RunUploader(
        documents_bucket="documents-test", audit_bucket="audit-test", client=client
    )


def _run_directory(tmp_path: Path) -> Path:
    run_root = tmp_path / "run"
    session = run_root / "documents" / new_correlation_id()
    session.mkdir(parents=True, mode=0o700)
    (session / DOCUMENT_NAME).write_text("SYNTHETIC TEST DOCUMENT", encoding="utf-8")
    audit = LocalJsonlAuditStore(run_root / "audit" / "events.jsonl")
    audit.append(
        SafeEventMetadata(
            correlation_id=new_correlation_id(),
            component="workflow",
            action="workflow_started",
            status="started",
            idempotency_key=new_idempotency_key(),
        )
    )
    return run_root


def _expected_put(bucket: str, key: str) -> dict[str, object]:
    return {
        "Bucket": bucket,
        "Key": key,
        "Body": ANY,
        "ContentType": ANY,
        "IfNoneMatch": "*",
        "ChecksumAlgorithm": "SHA256",
    }


def test_documents_upload_first_and_the_audit_file_last(tmp_path: Path) -> None:
    run_id, client = new_run_id(), _client()
    with Stubber(client) as stub:
        stub.add_response(
            "put_object",
            {},
            _expected_put("documents-test", f"documents/{run_id}/{DOCUMENT_NAME}"),
        )
        stub.add_response(
            "put_object", {}, _expected_put("audit-test", f"audit/{run_id}.jsonl")
        )
        _uploader(client).upload(run_id, _run_directory(tmp_path))
        stub.assert_no_pending_responses()


def _refuse_as_existing(stub: Stubber, stored: bytes) -> None:
    stub.add_client_error(
        "put_object", service_error_code="PreconditionFailed", http_status_code=412
    )
    stub.add_response("get_object", {"Body": io.BytesIO(stored)})


def test_an_existing_different_object_fails_and_the_audit_file_is_not_written(
    tmp_path: Path,
) -> None:
    client = _client()
    with Stubber(client) as stub:
        # No further call is stubbed: another write would raise a different error.
        _refuse_as_existing(stub, b"something else")
        with pytest.raises(RunUploadError) as captured:
            _uploader(client).upload(new_run_id(), _run_directory(tmp_path))
        stub.assert_no_pending_responses()
    assert str(captured.value) == "storage_upload_failed"


def test_a_refused_retry_succeeds_when_the_stored_bytes_match(tmp_path: Path) -> None:
    run_id, client, run_root = new_run_id(), _client(), _run_directory(tmp_path)
    document = next((run_root / "documents").glob("*/doc_*.txt")).read_bytes()
    audit = (run_root / "audit" / "events.jsonl").read_bytes()
    with Stubber(client) as stub:
        _refuse_as_existing(stub, document)
        _refuse_as_existing(stub, audit)
        _uploader(client).upload(run_id, run_root)
        stub.assert_no_pending_responses()


@pytest.mark.parametrize("stored", [b"", b"SYNTHETIC TEST DOCUMENT and more"])
def test_a_shorter_or_longer_stored_object_is_not_a_match(
    tmp_path: Path, stored: bytes
) -> None:
    client = _client()
    with Stubber(client) as stub:
        _refuse_as_existing(stub, stored)
        with pytest.raises(RunUploadError):
            _uploader(client).upload(new_run_id(), _run_directory(tmp_path))


@pytest.mark.parametrize("damage", ["broken_audit", "unexpected_file", "bad_run_id"])
def test_a_damaged_run_uploads_nothing(tmp_path: Path, damage: str) -> None:
    run_id, client, run_root = new_run_id(), _client(), _run_directory(tmp_path)
    if damage == "broken_audit":
        path = run_root / "audit" / "events.jsonl"
        path.write_bytes(path.read_bytes().replace(b'"sequence":1', b'"sequence":2'))
    elif damage == "unexpected_file":
        next((run_root / "documents").iterdir()).joinpath("notes.txt").write_text("x")
    else:
        run_id = "../escape"
    with Stubber(client):
        # No response is stubbed, so any request would fail differently.
        with pytest.raises(RunUploadError):
            _uploader(client).upload(run_id, run_root)


def test_the_two_buckets_must_differ() -> None:
    with pytest.raises(ValueError):
        S3RunUploader(documents_bucket="same", audit_bucket="same", client=object())
