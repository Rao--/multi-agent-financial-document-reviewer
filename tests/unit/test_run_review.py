"""Offline tests for the batch command; no network or AWS account."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from financial_reviewer.run_review import main

FIXTURES = Path(__file__).parents[1] / "fixtures"


class _FakeS3:
    """In-memory stand-in holding inbox objects and accepting uploads."""

    def __init__(self, inbox: dict[str, bytes], *, refuse_writes: bool = False) -> None:
        self.objects = dict(inbox)
        self.refuse_writes = refuse_writes

    def list_objects_v2(self, *, Bucket, Prefix, MaxKeys):
        keys = sorted(key for key in self.objects if key.startswith(Prefix))
        return {
            "Contents": [
                {"Key": key, "Size": len(self.objects[key])} for key in keys[:MaxKeys]
            ],
            "IsTruncated": len(keys) > MaxKeys,
        }

    def get_object(self, *, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}

    def put_object(self, *, Key, Body, **_):
        if self.refuse_writes:
            raise OSError("write refused")
        self.objects[Key] = Body

    def head_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {}


def _inbox(*, second_person: str = "SYNTHETIC PERSON ALPHA") -> dict[str, bytes]:
    pay_stub = (FIXTURES / "synthetic_pay_stub.txt").read_bytes()
    w2 = (FIXTURES / "synthetic_w2.txt").read_bytes()
    w2 = w2.replace(b"SYNTHETIC PERSON ALPHA", second_person.encode())
    return {"inbox/b1/pay_stub.txt": pay_stub, "inbox/b1/w2.txt": w2}


@pytest.fixture(autouse=True)
def s3_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINANCIAL_REVIEWER_STORAGE_BACKEND", "s3")
    monkeypatch.setenv("FINANCIAL_REVIEWER_DOCUMENTS_BUCKET", "documents-test")
    monkeypatch.setenv("FINANCIAL_REVIEWER_AUDIT_BUCKET", "audit-test")


ARGS = ["--batch", "b1", "--declared-synthetic"]


def test_a_batch_is_reviewed_stored_and_printed_without_content(capsys) -> None:
    # A name mismatch stops at the identity gate, so no model is called.
    client = _FakeS3(_inbox(second_person="SYNTHETIC PERSON BETA"))

    assert main(ARGS, s3_client=client) == 0

    printed = capsys.readouterr().out.strip().splitlines()[-1]
    result = json.loads(printed)
    assert result["status"] == "human_review"
    assert result["final_reason_code"] == "identity_mismatch"
    assert f"audit/{result['run_id']}.jsonl" in client.objects
    assert "SYNTHETIC PERSON" not in printed
    assert "$" not in printed


def test_a_run_that_cannot_be_stored_is_an_error(capsys) -> None:
    client = _FakeS3(
        _inbox(second_person="SYNTHETIC PERSON BETA"), refuse_writes=True
    )

    assert main(ARGS, s3_client=client) == 3
    assert "run_not_stored" in capsys.readouterr().err


@pytest.mark.parametrize(
    "inbox",
    [
        {},
        {"inbox/b1/pay_stub.txt": b"one file"},
        {**_inbox(), "inbox/b1/extra.txt": b"three files"},
        {"inbox/b1/a.txt": b"x" * (64 * 1024 + 1), "inbox/b1/b.txt": b"x"},
        {"inbox/b1/nested/a.txt": b"x", "inbox/b1/b.txt": b"x"},
    ],
)
def test_an_unacceptable_batch_is_refused_and_nothing_is_written(inbox) -> None:
    client = _FakeS3(inbox)

    assert main(ARGS, s3_client=client) == 1
    assert client.objects == inbox


@pytest.mark.parametrize(
    "argv",
    [["--batch", "b1"], ["--batch", "../other", "--declared-synthetic"]],
)
def test_bad_arguments_read_nothing(argv) -> None:
    assert main(argv, s3_client=object()) == 2


def test_local_storage_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("STORAGE_BACKEND", "DOCUMENTS_BUCKET", "AUDIT_BUCKET"):
        monkeypatch.delenv(f"FINANCIAL_REVIEWER_{name}")

    assert main(ARGS, s3_client=object()) == 2
