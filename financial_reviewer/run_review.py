"""Review one batch of documents from the S3 inbox, then exit.

Why this file exists:
    A batch job (an ECS task) needs one entry point that takes its input from
    S3 rather than from a developer's disk.

What it owns:
    The command-line contract, bounded reading of ``inbox/<batch>/``, and a
    content-free printed result.

What it excludes:
    It makes no release decision, never marks input as synthetic on the
    caller's behalf, and never prints document content or AWS messages.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from botocore.exceptions import BotoCoreError, ClientError

from financial_reviewer.foundation.config import (
    S3StorageSettings,
    UnsafeRuntimeConfigurationError,
    load_storage_settings,
)
from financial_reviewer.foundation.intake import (
    DEFAULT_MAX_DOCUMENT_BYTES,
    DocumentSubmission,
)
from financial_reviewer.local.run_upload import S3RunUploader, build_s3_client
from financial_reviewer.orchestration.income_review import (
    IncomeReviewBundle,
    IncomeReviewOrchestrator,
)

EXIT_COMPLETED: Final[int] = 0
EXIT_INPUT_ERROR: Final[int] = 1
EXIT_USAGE_ERROR: Final[int] = 2
EXIT_NOT_STORED: Final[int] = 3
_BATCH_NAME: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_DOCUMENTS_PER_BATCH: Final[int] = 2


class BatchInputError(RuntimeError):
    """The inbox batch is not exactly two acceptable documents."""


def read_batch(client: Any, bucket: str, batch: str) -> IncomeReviewBundle:
    """Read exactly two bounded text files under ``inbox/<batch>/``."""

    prefix = f"inbox/{batch}/"
    listing = client.list_objects_v2(
        Bucket=bucket,
        Prefix=prefix,
        MaxKeys=_DOCUMENTS_PER_BATCH + 1,
    )
    items = sorted(listing.get("Contents", []), key=lambda item: item["Key"])
    if listing.get("IsTruncated") or len(items) != _DOCUMENTS_PER_BATCH:
        raise BatchInputError()
    submissions = []
    for item in items:
        if item["Size"] > DEFAULT_MAX_DOCUMENT_BYTES:
            raise BatchInputError()
        body = client.get_object(Bucket=bucket, Key=item["Key"])["Body"]
        content = body.read(DEFAULT_MAX_DOCUMENT_BYTES + 1)
        if len(content) > DEFAULT_MAX_DOCUMENT_BYTES:
            raise BatchInputError()
        submissions.append(
            DocumentSubmission(
                filename=item["Key"].removeprefix(prefix),
                content_type="text/plain",
                content=content,
                declared_synthetic=True,
            )
        )
    return IncomeReviewBundle(documents=tuple(submissions))


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m financial_reviewer.run_review",
        description="Review one synthetic pay-stub and W-2 batch from the S3 inbox.",
    )
    parser.add_argument("--batch", required=True, help="folder name under inbox/")
    parser.add_argument(
        "--declared-synthetic",
        action="store_true",
        help="affirm that both documents are synthetic test data",
    )
    return parser.parse_args(argv)


def _fail(code: int, reason: str) -> int:
    print(json.dumps({"error": reason}), file=sys.stderr)
    return code


def _audit_stored(client: Any, bucket: str, run_id: str) -> bool:
    """The audit object is written last, so its presence means the run is stored."""

    try:
        client.head_object(Bucket=bucket, Key=f"audit/{run_id}.jsonl")
    except (ClientError, BotoCoreError):
        return False
    return True


def main(argv: Sequence[str] | None = None, *, s3_client: Any = None) -> int:
    """Run one batch and print its closed result as one JSON line."""

    args = _arguments(argv)
    if not args.declared_synthetic:
        return _fail(EXIT_USAGE_ERROR, "synthetic_declaration_required")
    if not _BATCH_NAME.fullmatch(args.batch):
        return _fail(EXIT_USAGE_ERROR, "invalid_batch_name")
    try:
        storage = load_storage_settings()
    except UnsafeRuntimeConfigurationError:
        return _fail(EXIT_USAGE_ERROR, "unsafe_configuration")
    if type(storage) is not S3StorageSettings:
        return _fail(EXIT_USAGE_ERROR, "s3_storage_required")

    client = s3_client if s3_client is not None else build_s3_client()
    try:
        bundle = read_batch(client, storage.documents_bucket, args.batch)
    except (BatchInputError, ClientError, BotoCoreError, ValueError):
        return _fail(EXIT_INPUT_ERROR, "invalid_batch")

    with tempfile.TemporaryDirectory(prefix="financial-review-") as work:
        try:
            orchestrator = IncomeReviewOrchestrator.local(
                Path(work) / "runtime",
                uploader=S3RunUploader(
                    documents_bucket=storage.documents_bucket,
                    audit_bucket=storage.audit_bucket,
                    client=client,
                ),
            )
        except UnsafeRuntimeConfigurationError:
            return _fail(EXIT_USAGE_ERROR, "unsafe_configuration")
        outcome = orchestrator.review(bundle)

    print(json.dumps(outcome.model_dump(mode="json", exclude_none=True)))
    if outcome.run_id is None or not _audit_stored(
        client, storage.audit_bucket, outcome.run_id
    ):
        return _fail(EXIT_NOT_STORED, "run_not_stored")
    return EXIT_COMPLETED


if __name__ == "__main__":
    sys.exit(main())
