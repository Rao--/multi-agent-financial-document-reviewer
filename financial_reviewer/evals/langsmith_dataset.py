"""Synchronize the Task 4 pilot manifest through a dataset-only LangSmith boundary.

The installed LangSmith SDK's high-level dataset helpers may perform unrelated
``/sessions`` and ``/info`` reads or choose attachment-capable multipart routes.
This adapter deliberately uses the SDK's authenticated request transport while
allowing only the small JSON dataset/example API needed by Task 4.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from typing import Final, Literal, TypeAlias, cast
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from langsmith import Client
from langsmith.utils import (
    LangSmithAuthError,
    LangSmithConnectionError,
    LangSmithError,
    LangSmithRateLimitError,
    LangSmithRequestTimeout,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from requests import PreparedRequest, Response, Session
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import HTTPError, Timeout
from urllib3.util import Retry

from financial_reviewer.evals.langsmith_runtime import (
    LANGSMITH_EVALUATION_API_URL,
    LangSmithEvalConfigurationError,
    LangSmithEvalSettings,
    validate_langsmith_eval_settings,
)
from financial_reviewer.evals.pilot_dataset import (
    TASK4_CANDIDATE_DATASET_VERSION,
    TASK4_PILOT_CASE_IDS,
    TASK4_PILOT_DATASET_DESCRIPTION,
    TASK4_PILOT_DATASET_NAME,
    Task4PilotExample,
    Task4PilotInput,
    Task4PilotManifest,
    Task4PilotReferenceOutput,
)


_DATASET_CONTRACT_VERSION: Final[str] = "task4-pilot-dataset-v1"
_DATASET_SYNC_OWNER: Final[str] = "financial_reviewer.evals.task4"
_LANGSMITH_MANAGED_METADATA_KEY: Final[str] = "dataset_split"
_LANGSMITH_DEFAULT_DATASET_SPLIT: Final[str] = "base"
_CLIENT_TIMEOUT_MS: Final[tuple[int, int]] = (5_000, 15_000)
_PAGE_SIZE: Final[int] = 100
_MAX_RESPONSE_ROWS: Final[int] = 1_000
_MAX_REQUEST_BODY_BYTES: Final[int] = 262_144

Task4DatasetSyncFailureCode: TypeAlias = Literal[
    "configuration_invalid",
    "transport_rejected",
    "authentication_failed",
    "connection_timeout",
    "connection_failed",
    "rate_limited",
    "service_unavailable",
    "response_invalid",
    "dataset_contract_mismatch",
    "example_set_mismatch",
    "write_failed",
    "verification_failed",
]


class Task4DatasetSyncError(RuntimeError):
    """Fixed-code synchronization failure that never renders a remote payload."""

    def __init__(self, code: Task4DatasetSyncFailureCode) -> None:
        self.code = code
        super().__init__(code)


class _Task4DatasetTransportRejected(RuntimeError):
    def __init__(self) -> None:
        super().__init__("task4_dataset_transport_rejected_request")


class Task4DatasetSyncReceipt(BaseModel):
    """Closed proof that one three-example reconciliation passed readback."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )

    receipt_schema_version: Literal["1"] = "1"
    dataset_name: Literal["financial-reviewer-e2e-golden"] = (
        TASK4_PILOT_DATASET_NAME
    )
    dataset_id: UUID
    dataset_created: bool
    examples_created: int = Field(strict=True, ge=0, le=3)
    examples_updated: int = Field(strict=True, ge=0, le=3)
    examples_unchanged: int = Field(strict=True, ge=0, le=3)
    verified_example_count: Literal[3] = 3

    @model_validator(mode="after")
    def require_exact_reconciliation_total(self) -> "Task4DatasetSyncReceipt":
        if (
            self.examples_created
            + self.examples_updated
            + self.examples_unchanged
            != 3
        ):
            raise ValueError("pilot reconciliation count is inconsistent")
        return self


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def _schema_digest(schema: Mapping[str, object]) -> str:
    return hashlib.sha256(_canonical_json_bytes(schema)).hexdigest()


def _input_schema() -> dict[str, object]:
    return cast(dict[str, object], Task4PilotInput.model_json_schema())


def _output_schema() -> dict[str, object]:
    return cast(dict[str, object], Task4PilotReferenceOutput.model_json_schema())


def _dataset_metadata() -> dict[str, str]:
    return {
        "dataset_contract_version": _DATASET_CONTRACT_VERSION,
        "input_schema_sha256": _schema_digest(_input_schema()),
        "label_status": "candidate_not_golden",
        "manifest_schema_version": "1",
        "output_schema_sha256": _schema_digest(_output_schema()),
        "source_dataset_version": TASK4_CANDIDATE_DATASET_VERSION,
        "synchronization_owner": _DATASET_SYNC_OWNER,
    }


def _dataset_create_body() -> dict[str, object]:
    return {
        "name": TASK4_PILOT_DATASET_NAME,
        "description": TASK4_PILOT_DATASET_DESCRIPTION,
        "data_type": "kv",
        "inputs_schema_definition": _input_schema(),
        "outputs_schema_definition": _output_schema(),
        "extra": {
            "metadata": _dataset_metadata(),
            "source": "sdk",
        },
    }


def _desired_example_payload(example: Task4PilotExample) -> dict[str, object]:
    safe = Task4PilotExample.model_validate(
        example.model_dump(mode="python", warnings="none")
    )
    return cast(dict[str, object], safe.model_dump(mode="json", warnings="none"))


def _decode_json_body(body: object) -> object:
    if isinstance(body, str):
        encoded = body.encode("utf-8")
    elif isinstance(body, bytes):
        encoded = body
    else:
        raise _Task4DatasetTransportRejected()
    if not encoded or len(encoded) > _MAX_REQUEST_BODY_BYTES:
        raise _Task4DatasetTransportRejected()
    try:
        return json.loads(encoded)
    except (UnicodeError, json.JSONDecodeError):
        raise _Task4DatasetTransportRejected() from None


def _caused_by(exception: BaseException, expected: type[BaseException]) -> bool:
    """Inspect exception types only; never render a potentially sensitive message."""

    current: BaseException | None = exception
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        if isinstance(current, expected):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def _http_status_from_exception(exception: BaseException) -> int | None:
    """Recover only an HTTP status from an SDK wrapper; never inspect its body."""

    current: BaseException | None = exception
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        if isinstance(current, HTTPError) and current.response is not None:
            return current.response.status_code
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


def _http_failure_code(
    *,
    method: Literal["GET", "POST", "PATCH"],
    status: int,
) -> Task4DatasetSyncFailureCode:
    if status in (401, 403):
        return "authentication_failed"
    if status in (408, 504):
        return "connection_timeout"
    if status == 429:
        return "rate_limited"
    if status >= 500:
        return "service_unavailable"
    if method in {"POST", "PATCH"}:
        return "write_failed"
    return "response_invalid"


class _Task4DatasetOnlySession(Session):
    """Allow only the fixed Task 4 JSON dataset/example request shapes."""

    def __init__(self, manifest: Task4PilotManifest) -> None:
        super().__init__()
        self.trust_env = False
        self.proxies = {}
        self.__dataset_id: UUID | None = None
        self.__desired_examples = {
            str(example.id): _desired_example_payload(example)
            for example in manifest.examples
        }

    def authorize_dataset(self, dataset_id: UUID) -> None:
        if self.__dataset_id is not None and self.__dataset_id != dataset_id:
            raise _Task4DatasetTransportRejected()
        self.__dataset_id = dataset_id

    def _allowed_route(self, method: str, path: str) -> bool:
        if path == "/datasets":
            return method in {"GET", "POST"}
        if path == "/examples":
            return method in {"GET", "POST"}
        if method == "PATCH" and path.startswith("/examples/"):
            return path.removeprefix("/examples/") in self.__desired_examples
        return False

    def _validate_origin_and_route(self, method: str, url: str) -> None:
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or parsed.netloc != "api.smith.langchain.com"
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port not in (None, 443)
            or parsed.fragment
            or not self._allowed_route(method, parsed.path)
        ):
            raise _Task4DatasetTransportRejected()

    def _validate_query(self, method: str, url: str) -> None:
        parsed = urlsplit(url)
        query = parse_qs(parsed.query, keep_blank_values=True)
        if method == "POST" or method == "PATCH":
            if query:
                raise _Task4DatasetTransportRejected()
            return
        if parsed.path == "/datasets":
            if set(query) != {"limit", "name", "offset"}:
                raise _Task4DatasetTransportRejected()
            if query["name"] != [TASK4_PILOT_DATASET_NAME]:
                raise _Task4DatasetTransportRejected()
        elif parsed.path == "/examples":
            if set(query) != {
                "dataset",
                "inline_s3_urls",
                "limit",
                "offset",
                "select",
            }:
                raise _Task4DatasetTransportRejected()
            if self.__dataset_id is None:
                raise _Task4DatasetTransportRejected()
            if query["dataset"] != [str(self.__dataset_id)]:
                raise _Task4DatasetTransportRejected()
            if query["inline_s3_urls"] != ["false"]:
                raise _Task4DatasetTransportRejected()
            if query["select"] != ["attachment_urls", "outputs", "metadata"]:
                raise _Task4DatasetTransportRejected()
        else:
            raise _Task4DatasetTransportRejected()
        try:
            limit = int(query["limit"][0])
            offset = int(query["offset"][0])
        except (KeyError, TypeError, ValueError):
            raise _Task4DatasetTransportRejected() from None
        if limit != _PAGE_SIZE or offset < 0:
            raise _Task4DatasetTransportRejected()

    def _validate_dataset_body(self, value: object) -> None:
        if value != _dataset_create_body():
            raise _Task4DatasetTransportRejected()

    def _validate_example_body(
        self,
        *,
        method: str,
        path: str,
        value: object,
    ) -> None:
        if type(value) is not dict or self.__dataset_id is None:
            raise _Task4DatasetTransportRejected()
        payload = cast(dict[str, object], value)
        expected_keys = {"dataset_id", "id", "inputs", "metadata", "outputs"}
        if method == "POST":
            expected_keys.add("created_at")
        if set(payload) != expected_keys:
            raise _Task4DatasetTransportRejected()
        if payload.get("dataset_id") != str(self.__dataset_id):
            raise _Task4DatasetTransportRejected()
        example_id = payload.get("id")
        if type(example_id) is not str or example_id not in self.__desired_examples:
            raise _Task4DatasetTransportRejected()
        if method == "PATCH" and path != f"/examples/{example_id}":
            raise _Task4DatasetTransportRejected()
        if method == "POST":
            created_at = payload.get("created_at")
            if type(created_at) is not str:
                raise _Task4DatasetTransportRejected()
            try:
                parsed_created_at = datetime.fromisoformat(
                    created_at.replace("Z", "+00:00")
                )
            except ValueError:
                raise _Task4DatasetTransportRejected() from None
            if (
                parsed_created_at.tzinfo is None
                or parsed_created_at.utcoffset() is None
            ):
                raise _Task4DatasetTransportRejected()
        desired = self.__desired_examples[example_id]
        if any(payload.get(key) != desired[key] for key in ("id", "inputs", "outputs", "metadata")):
            raise _Task4DatasetTransportRejected()

    def _validate_prepared(self, request: PreparedRequest) -> None:
        method = request.method.upper() if request.method else ""
        url = request.url or ""
        self._validate_origin_and_route(method, url)
        self._validate_query(method, url)
        path = urlsplit(url).path
        if method == "GET":
            if request.body not in (None, b"", ""):
                raise _Task4DatasetTransportRejected()
            return
        content_type = request.headers.get("Content-Type", "").split(";", 1)[0]
        if content_type != "application/json":
            raise _Task4DatasetTransportRejected()
        value = _decode_json_body(request.body)
        if path == "/datasets":
            self._validate_dataset_body(value)
        else:
            self._validate_example_body(method=method, path=path, value=value)

    def request(self, method: str, url: str, **kwargs: object) -> Response:
        upper_method = method.upper()
        self._validate_origin_and_route(upper_method, url)
        if urlsplit(url).query:
            raise _Task4DatasetTransportRejected()
        if kwargs.get("files") is not None or kwargs.get("json") is not None:
            raise _Task4DatasetTransportRejected()
        kwargs["allow_redirects"] = False
        return super().request(upper_method, url, **kwargs)

    def send(self, request: PreparedRequest, **kwargs: object) -> Response:
        self._validate_prepared(request)
        if kwargs.get("allow_redirects") is not False:
            raise _Task4DatasetTransportRejected()
        proxies = kwargs.get("proxies")
        if proxies not in (None, {}):
            raise _Task4DatasetTransportRejected()
        if kwargs.get("verify", True) is not True or kwargs.get("cert") is not None:
            raise _Task4DatasetTransportRejected()
        return super().send(request, **kwargs)


def _dataset_contract_matches(raw: object) -> tuple[bool, UUID | None]:
    if type(raw) is not dict:
        return False, None
    record = cast(dict[str, object], raw)
    try:
        dataset_id = UUID(str(record["id"]))
    except (KeyError, TypeError, ValueError):
        return False, None
    input_schema = record.get(
        "inputs_schema_definition",
        record.get("inputs_schema"),
    )
    output_schema = record.get(
        "outputs_schema_definition",
        record.get("outputs_schema"),
    )
    metadata = record.get("metadata")
    if metadata is None:
        extra = record.get("extra")
        if type(extra) is dict:
            metadata = extra.get("metadata")
    metadata_matches = type(metadata) is dict and all(
        metadata.get(key) == value for key, value in _dataset_metadata().items()
    )
    matches = (
        record.get("name") == TASK4_PILOT_DATASET_NAME
        and record.get("description") == TASK4_PILOT_DATASET_DESCRIPTION
        and record.get("data_type") == "kv"
        and input_schema == _input_schema()
        and output_schema == _output_schema()
        and metadata_matches
    )
    return matches, dataset_id


class _Task4DatasetGateway:
    """Own the only client capable of issuing Task 4 dataset requests."""

    __slots__ = ("__client", "__closed", "__session", "__settings")

    def __init__(
        self,
        *,
        settings: LangSmithEvalSettings,
        manifest: Task4PilotManifest,
    ) -> None:
        try:
            validated = validate_langsmith_eval_settings(settings)
            safe_manifest = Task4PilotManifest.model_validate(
                manifest.model_dump(mode="python", warnings="none")
            )
        except (AttributeError, TypeError, ValueError, ValidationError):
            raise Task4DatasetSyncError("configuration_invalid") from None
        if validated.api_url != LANGSMITH_EVALUATION_API_URL:
            raise Task4DatasetSyncError("configuration_invalid")
        session = _Task4DatasetOnlySession(safe_manifest)
        try:
            client = Client(
                api_url=validated.api_url,
                api_key=validated.api_key.get_secret_value(),
                workspace_id=(
                    str(validated.workspace_id)
                    if validated.workspace_id is not None
                    else ""
                ),
                session=session,
                retry_config=Retry(
                    total=0,
                    connect=0,
                    read=0,
                    redirect=0,
                    status=0,
                    other=0,
                ),
                timeout_ms=_CLIENT_TIMEOUT_MS,
                auto_batch_tracing=False,
                hide_inputs=True,
                hide_outputs=True,
                hide_metadata=True,
                omit_traced_runtime_info=True,
                tracing_mode="langsmith",
                tracing_sampling_rate=0.0,
            )
        except Exception:
            session.close()
            raise Task4DatasetSyncError("configuration_invalid") from None
        self.__settings = validated
        self.__session = session
        self.__client = client
        self.__closed = False

    def _request_json(
        self,
        method: Literal["GET", "POST", "PATCH"],
        path: str,
        *,
        params: dict[str, object] | None = None,
        body: dict[str, object] | None = None,
    ) -> object:
        if self.__closed:
            raise Task4DatasetSyncError("configuration_invalid")
        kwargs: dict[str, object] = {}
        if params is not None:
            kwargs["params"] = params
        if body is not None:
            kwargs["headers"] = {
                **self.__client._headers,
                "Content-Type": "application/json",
            }
            kwargs["data"] = _canonical_json_bytes(body)
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                response = self.__client.request_with_retries(
                    method,
                    path,
                    stop_after_attempt=1,
                    **kwargs,
                )
                response.raise_for_status()
                return response.json()
        except _Task4DatasetTransportRejected:
            raise Task4DatasetSyncError("transport_rejected") from None
        except (LangSmithAuthError,) as exc:
            raise Task4DatasetSyncError("authentication_failed") from None
        except (LangSmithRequestTimeout, Timeout):
            raise Task4DatasetSyncError("connection_timeout") from None
        except LangSmithConnectionError as exc:
            code = (
                "connection_timeout"
                if _caused_by(exc, Timeout)
                else "connection_failed"
            )
            raise Task4DatasetSyncError(code) from None
        except RequestsConnectionError as exc:
            code = (
                "connection_timeout"
                if _caused_by(exc, Timeout)
                else "connection_failed"
            )
            raise Task4DatasetSyncError(code) from None
        except LangSmithRateLimitError:
            raise Task4DatasetSyncError("rate_limited") from None
        except HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else 0
            raise Task4DatasetSyncError(
                _http_failure_code(method=method, status=status)
            ) from None
        except LangSmithError as exc:
            if _caused_by(exc, _Task4DatasetTransportRejected):
                code: Task4DatasetSyncFailureCode = "transport_rejected"
            elif (status := _http_status_from_exception(exc)) is not None:
                code = _http_failure_code(method=method, status=status)
            elif _caused_by(exc, Timeout):
                code = "connection_timeout"
            else:
                code = "service_unavailable"
            raise Task4DatasetSyncError(code) from None
        except (ValueError, TypeError):
            raise Task4DatasetSyncError("response_invalid") from None

    def _list_pages(
        self,
        path: Literal["/datasets", "/examples"],
        *,
        fixed_params: dict[str, object],
    ) -> list[object]:
        rows: list[object] = []
        offset = 0
        while True:
            payload = self._request_json(
                "GET",
                path,
                params={
                    **fixed_params,
                    "limit": _PAGE_SIZE,
                    "offset": offset,
                },
            )
            if type(payload) is not list:
                raise Task4DatasetSyncError("response_invalid")
            page = cast(list[object], payload)
            rows.extend(page)
            if len(rows) > _MAX_RESPONSE_ROWS:
                raise Task4DatasetSyncError("response_invalid")
            if len(page) < _PAGE_SIZE:
                return rows
            offset += len(page)

    def list_named_datasets(self) -> list[object]:
        return self._list_pages(
            "/datasets",
            fixed_params={"name": TASK4_PILOT_DATASET_NAME},
        )

    def create_dataset(self) -> None:
        self._request_json("POST", "/datasets", body=_dataset_create_body())

    def authorize_dataset(self, dataset_id: UUID) -> None:
        self.__session.authorize_dataset(dataset_id)

    def list_examples(self, dataset_id: UUID) -> list[object]:
        self.authorize_dataset(dataset_id)
        return self._list_pages(
            "/examples",
            fixed_params={
                "dataset": str(dataset_id),
                "inline_s3_urls": "false",
                "select": ["attachment_urls", "outputs", "metadata"],
            },
        )

    def create_example(self, dataset_id: UUID, example: Task4PilotExample) -> None:
        desired = _desired_example_payload(example)
        body = {
            **desired,
            "dataset_id": str(dataset_id),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.authorize_dataset(dataset_id)
        self._request_json("POST", "/examples", body=body)

    def update_example(self, dataset_id: UUID, example: Task4PilotExample) -> None:
        desired = _desired_example_payload(example)
        body = {**desired, "dataset_id": str(dataset_id)}
        self.authorize_dataset(dataset_id)
        self._request_json(
            "PATCH",
            f"/examples/{example.id}",
            body=body,
        )

    def close(self) -> None:
        if self.__closed:
            return
        self.__closed = True
        try:
            self.__client.close(timeout=0)
        except Exception:
            pass


def _resolve_dataset(
    gateway: _Task4DatasetGateway,
) -> tuple[UUID, bool]:
    datasets = gateway.list_named_datasets()
    if len(datasets) > 1:
        raise Task4DatasetSyncError("dataset_contract_mismatch")
    created = not datasets
    if created:
        gateway.create_dataset()
        datasets = gateway.list_named_datasets()
    if len(datasets) != 1:
        raise Task4DatasetSyncError("verification_failed")
    matches, dataset_id = _dataset_contract_matches(datasets[0])
    if not matches or dataset_id is None:
        raise Task4DatasetSyncError("dataset_contract_mismatch")
    gateway.authorize_dataset(dataset_id)
    return dataset_id, created


def _index_existing_examples(
    rows: list[object],
    *,
    dataset_id: UUID,
    desired: Mapping[UUID, Task4PilotExample],
) -> dict[UUID, dict[str, object]]:
    indexed: dict[UUID, dict[str, object]] = {}
    for raw in rows:
        if type(raw) is not dict:
            raise Task4DatasetSyncError("response_invalid")
        row = cast(dict[str, object], raw)
        try:
            example_id = UUID(str(row["id"]))
            observed_dataset_id = UUID(str(row["dataset_id"]))
        except (KeyError, TypeError, ValueError):
            raise Task4DatasetSyncError("response_invalid") from None
        if example_id in indexed:
            raise Task4DatasetSyncError("example_set_mismatch")
        if example_id not in desired or observed_dataset_id != dataset_id:
            raise Task4DatasetSyncError("example_set_mismatch")
        if (
            row.get("source_run_id") is not None
            or row.get("attachment_urls") not in (None, {})
            or row.get("attachments") not in (None, {})
        ):
            raise Task4DatasetSyncError("example_set_mismatch")
        expected = _desired_example_payload(desired[example_id])
        if row.get("inputs") != expected["inputs"]:
            raise Task4DatasetSyncError("example_set_mismatch")
        metadata = _normalized_remote_example_metadata(row.get("metadata"))
        if (
            metadata is None
            or metadata.get("synchronization_owner") != _DATASET_SYNC_OWNER
        ):
            raise Task4DatasetSyncError("example_set_mismatch")
        indexed[example_id] = row
    return indexed


def _normalized_remote_example_metadata(
    value: object,
) -> dict[str, object] | None:
    """Remove only LangSmith's observed, fixed, platform-owned split marker.

    LangSmith adds ``dataset_split=["base"]`` to examples created without an
    explicit split.  It is not part of our candidate-example contract.  Any
    other shape or value is rejected rather than silently normalized.
    """

    if type(value) is not dict:
        return None
    metadata = dict(cast(dict[str, object], value))
    if _LANGSMITH_MANAGED_METADATA_KEY in metadata:
        split = metadata.pop(_LANGSMITH_MANAGED_METADATA_KEY)
        if (
            type(split) is not list
            or len(split) != 1
            or split[0] != _LANGSMITH_DEFAULT_DATASET_SPLIT
        ):
            return None
    return metadata


def _example_matches_desired(
    row: Mapping[str, object],
    desired: Task4PilotExample,
) -> bool:
    payload = _desired_example_payload(desired)
    return (
        row.get("inputs") == payload["inputs"]
        and row.get("outputs") == payload["outputs"]
        and _normalized_remote_example_metadata(row.get("metadata"))
        == payload["metadata"]
    )


def _verify_exact_examples(
    rows: list[object],
    *,
    dataset_id: UUID,
    desired: Mapping[UUID, Task4PilotExample],
) -> None:
    indexed = _index_existing_examples(
        rows,
        dataset_id=dataset_id,
        desired=desired,
    )
    if set(indexed) != set(desired) or len(indexed) != 3:
        raise Task4DatasetSyncError("verification_failed")
    if any(
        not _example_matches_desired(indexed[example_id], example)
        for example_id, example in desired.items()
    ):
        raise Task4DatasetSyncError("verification_failed")


def synchronize_task4_pilot_dataset(
    *,
    settings: LangSmithEvalSettings,
    manifest: Task4PilotManifest,
) -> Task4DatasetSyncReceipt:
    """Reconcile and read back exactly three safe candidate examples."""

    if type(manifest) is not Task4PilotManifest:
        raise Task4DatasetSyncError("configuration_invalid")
    try:
        safe_manifest = Task4PilotManifest.model_validate(
            manifest.model_dump(mode="python", warnings="none")
        )
        gateway = _Task4DatasetGateway(
            settings=settings,
            manifest=safe_manifest,
        )
    except Task4DatasetSyncError:
        raise
    except (LangSmithEvalConfigurationError, AttributeError, TypeError, ValueError):
        raise Task4DatasetSyncError("configuration_invalid") from None

    try:
        dataset_id, dataset_created = _resolve_dataset(gateway)
        desired = {example.id: example for example in safe_manifest.examples}
        rows = gateway.list_examples(dataset_id)
        indexed = _index_existing_examples(
            rows,
            dataset_id=dataset_id,
            desired=desired,
        )

        created_count = 0
        updated_count = 0
        unchanged_count = 0
        for example in safe_manifest.examples:
            existing = indexed.get(example.id)
            if existing is None:
                gateway.create_example(dataset_id, example)
                created_count += 1
            elif _example_matches_desired(existing, example):
                unchanged_count += 1
            else:
                gateway.update_example(dataset_id, example)
                updated_count += 1

        final_rows = gateway.list_examples(dataset_id)
        _verify_exact_examples(
            final_rows,
            dataset_id=dataset_id,
            desired=desired,
        )
        return Task4DatasetSyncReceipt(
            dataset_id=dataset_id,
            dataset_created=dataset_created,
            examples_created=created_count,
            examples_updated=updated_count,
            examples_unchanged=unchanged_count,
        )
    finally:
        gateway.close()


__all__ = [
    "Task4DatasetSyncError",
    "Task4DatasetSyncReceipt",
    "synchronize_task4_pilot_dataset",
]
