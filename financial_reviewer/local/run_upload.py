"""Upload one finished review run to S3: its documents, then its audit file.

Why this file exists:
    A run is one bundle of documents.  It is written to local disk while it is
    processed and copied to S3 once, when it ends.  Documents and the audit file
    share the run ID so the two buckets can be read side by side.

What it owns:
    Run IDs, the S3 key layout, pre-upload checks, and conditional creates.

What it excludes:
    It never overwrites or deletes an object, never changes a review result, and
    reports one closed failure code with no path, content, or AWS message.
"""

from __future__ import annotations

import re
import stat
from pathlib import Path
from typing import Any, Final
from uuid import uuid4

import botocore.session
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from financial_reviewer.local.observability import (
    LocalJsonlAuditStore,
    ObservabilityError,
)

_REGION: Final[str] = "us-east-1"
_RUN_ID: Final[re.Pattern[str]] = re.compile(r"\Arun_[0-9a-f]{32}\Z")
_SESSION_NAME: Final[re.Pattern[str]] = re.compile(r"\Acorr_[0-9a-f]{32}\Z")
_DOCUMENT_NAME: Final[re.Pattern[str]] = re.compile(r"\Adoc_[0-9a-f]{32}\.txt\Z")
_MAX_DOCUMENT_BYTES: Final[int] = 10 * 1024 * 1024
_MAX_AUDIT_BYTES: Final[int] = 64 * 1024 * 1024


class RunUploadError(RuntimeError):
    """Sanitized upload failure."""

    code: Final[str] = "storage_upload_failed"

    def __init__(self) -> None:
        super().__init__(self.code)


def new_run_id() -> str:
    """Return an opaque ID that carries no customer or document information."""

    return f"run_{uuid4().hex}"


def build_s3_client() -> Any:
    """Create the S3 client with bounded timeouts and attempts."""

    return botocore.session.get_session().create_client(
        "s3",
        region_name=_REGION,
        config=Config(
            connect_timeout=5,
            read_timeout=30,
            retries={"total_max_attempts": 2, "mode": "standard"},
        ),
    )


class S3RunUploader:
    """Copy one run directory to the documents and audit-record buckets."""

    __slots__ = ("_audit_bucket", "_client", "_documents_bucket")

    def __init__(
        self,
        *,
        documents_bucket: str,
        audit_bucket: str,
        client: Any,
    ) -> None:
        if not documents_bucket or not audit_bucket or documents_bucket == audit_bucket:
            raise ValueError("two distinct bucket names are required")
        self._documents_bucket = documents_bucket
        self._audit_bucket = audit_bucket
        self._client = client

    def upload(self, run_id: str, run_root: Path) -> None:
        """Verify the run, upload its documents, then its audit file last.

        The audit object is the completion marker: if it exists, every document
        of the run was uploaded before it.
        """

        if not _RUN_ID.fullmatch(run_id):
            raise RunUploadError()
        try:
            audit = _read_regular_file(
                run_root / "audit" / "events.jsonl",
                _MAX_AUDIT_BYTES,
            )
            records, _ = LocalJsonlAuditStore.verify_chain(audit)
            if not records:
                raise RunUploadError()
            for name, payload in _run_documents(run_root / "documents"):
                self._create(
                    self._documents_bucket,
                    f"documents/{run_id}/{name}",
                    payload,
                    "text/plain; charset=utf-8",
                )
            self._create(
                self._audit_bucket,
                f"audit/{run_id}.jsonl",
                audit,
                "application/x-ndjson",
            )
        except (ObservabilityError, ClientError, BotoCoreError, OSError):
            raise RunUploadError() from None

    def _create(self, bucket: str, key: str, body: bytes, content_type: str) -> None:
        """Create one new object; an existing key is never replaced.

        If S3 stored a write but the reply was lost, the automatic retry is
        refused because the key exists.  That counts as success only when the
        stored bytes are exactly the bytes being written.
        """

        try:
            self._client.put_object(
                Bucket=bucket,
                Key=key,
                Body=body,
                ContentType=content_type,
                IfNoneMatch="*",
                ChecksumAlgorithm="SHA256",
            )
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") != "PreconditionFailed":
                raise
            stored = self._client.get_object(Bucket=bucket, Key=key)["Body"]
            if stored.read(len(body) + 1) != body:
                raise RunUploadError() from None


def _read_regular_file(path: Path, limit: int) -> bytes:
    """Read one bounded regular file without accepting a symbolic link."""

    metadata = path.lstat()
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > limit:
        raise RunUploadError()
    return path.read_bytes()


def _run_documents(root: Path) -> tuple[tuple[str, bytes], ...]:
    """Read every stored document of the run and reject anything unexpected."""

    documents: list[tuple[str, bytes]] = []
    for session in sorted(root.iterdir()):
        if (
            session.is_symlink()
            or not session.is_dir()
            or not _SESSION_NAME.fullmatch(session.name)
        ):
            raise RunUploadError()
        for path in sorted(session.iterdir()):
            if not _DOCUMENT_NAME.fullmatch(path.name):
                raise RunUploadError()
            documents.append((path.name, _read_regular_file(path, _MAX_DOCUMENT_BYTES)))
    return tuple(documents)
