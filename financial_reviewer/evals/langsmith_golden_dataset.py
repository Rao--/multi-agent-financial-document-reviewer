"""Publish the reviewed Task 6 mapping as one tagged LangSmith dataset version.

The Task 4 pilot and Task 6 mapping deliberately share a dataset identity and
three deterministic example IDs.  This adapter therefore performs a constrained
native-version migration: it accepts only the exact Task 4 predecessor (or a
safe, resumable Task 6-owned partial state), reconciles the 40 reviewed examples,
tags the resulting version, and verifies every example as of that exact version.

Only dataset, example, and dataset-version requests are possible through the
transport below.  It cannot create runs, traces, experiments, feedback, queues,
or attachments, and it never renders a remote response or exception message.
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
    LangSmithNotFoundError,
    LangSmithRateLimitError,
    LangSmithRequestTimeout,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from requests import PreparedRequest, Response, Session
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import HTTPError, Timeout
from urllib3.util import Retry

from financial_reviewer.evals.golden_dataset import (
    TASK6_GOLDEN_DATASET_DESCRIPTION,
    TASK6_GOLDEN_DATASET_NAME,
    TASK6_GOLDEN_DATASET_VERSION,
    TASK6_REVIEWED_CSV_SHA256,
    Task6GoldenExample,
    Task6GoldenInput,
    Task6GoldenManifest,
    Task6GoldenReferenceOutput,
)
from financial_reviewer.evals.langsmith_dataset import (
    _dataset_contract_matches as _task4_dataset_contract_matches,
)
from financial_reviewer.evals.langsmith_dataset import (
    _desired_example_payload as _task4_desired_example_payload,
)
from financial_reviewer.evals.langsmith_runtime import (
    LANGSMITH_EVALUATION_API_URL,
    LangSmithEvalConfigurationError,
    LangSmithEvalSettings,
    validate_langsmith_eval_settings,
)
from financial_reviewer.evals.pilot_dataset import (
    Task4PilotExample,
    Task4PilotManifest,
    load_task4_pilot_manifest,
)


TASK6_GOLDEN_CANDIDATE_TAG: Final[str] = (
    "week4-tool-path-approved-candidate-v1"
)
"""Immutable logical name for the reviewed Task 6 candidate version."""

_DATASET_CONTRACT_VERSION: Final[str] = "task6-golden-candidate-dataset-v1"
_DATASET_SYNC_OWNER: Final[str] = "financial_reviewer.evals.task6"
_LANGSMITH_MANAGED_METADATA_KEY: Final[str] = "dataset_split"
_LANGSMITH_DEFAULT_DATASET_SPLIT: Final[str] = "base"
_CLIENT_TIMEOUT_MS: Final[tuple[int, int]] = (5_000, 15_000)
_PAGE_SIZE: Final[int] = 100
_MAX_RESPONSE_ROWS: Final[int] = 1_000
_MAX_REQUEST_BODY_BYTES: Final[int] = 262_144

Task6GoldenDatasetSyncFailureCode: TypeAlias = Literal[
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
    "version_contract_mismatch",
    "write_failed",
    "verification_failed",
]


class Task6GoldenDatasetSyncError(RuntimeError):
    """Fixed-code synchronization failure that never renders remote content."""

    def __init__(self, code: Task6GoldenDatasetSyncFailureCode) -> None:
        self.code = code
        super().__init__(code)


class _Task6GoldenDatasetTransportRejected(RuntimeError):
    def __init__(self) -> None:
        super().__init__("task6_golden_dataset_transport_rejected_request")


class Task6GoldenDatasetSyncReceipt(BaseModel):
    """Closed proof that one exact tagged 40-example version was read back."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )

    receipt_schema_version: Literal["1"] = "1"
    dataset_name: Literal["financial-reviewer-e2e-golden"] = (
        TASK6_GOLDEN_DATASET_NAME
    )
    dataset_id: UUID
    dataset_created: bool
    version_tag: Literal["week4-tool-path-approved-candidate-v1"] = (
        TASK6_GOLDEN_CANDIDATE_TAG
    )
    version_as_of: datetime
    version_tag_created: bool
    examples_created: int = Field(strict=True, ge=0, le=40)
    examples_updated: int = Field(strict=True, ge=0, le=40)
    examples_unchanged: int = Field(strict=True, ge=0, le=40)
    verified_example_count: Literal[40] = 40

    @model_validator(mode="after")
    def require_exact_reconciliation(self) -> "Task6GoldenDatasetSyncReceipt":
        if (
            self.examples_created
            + self.examples_updated
            + self.examples_unchanged
            != 40
        ):
            raise ValueError("golden reconciliation count is inconsistent")
        if (
            self.version_as_of.tzinfo is None
            or self.version_as_of.utcoffset() != timezone.utc.utcoffset(None)
        ):
            raise ValueError("dataset version timestamp must be UTC")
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
    return cast(dict[str, object], Task6GoldenInput.model_json_schema())


def _output_schema() -> dict[str, object]:
    return cast(dict[str, object], Task6GoldenReferenceOutput.model_json_schema())


def _dataset_metadata() -> dict[str, str]:
    return {
        "dataset_contract_version": _DATASET_CONTRACT_VERSION,
        "input_schema_sha256": _schema_digest(_input_schema()),
        "label_status": "tool_path_approved_candidate",
        "manifest_schema_version": "1",
        "output_schema_sha256": _schema_digest(_output_schema()),
        "reviewed_csv_sha256": TASK6_REVIEWED_CSV_SHA256,
        "source_dataset_version": TASK6_GOLDEN_DATASET_VERSION,
        "synchronization_owner": _DATASET_SYNC_OWNER,
        "version_tag": TASK6_GOLDEN_CANDIDATE_TAG,
    }


def _dataset_create_body() -> dict[str, object]:
    return {
        "name": TASK6_GOLDEN_DATASET_NAME,
        "description": TASK6_GOLDEN_DATASET_DESCRIPTION,
        "data_type": "kv",
        "inputs_schema_definition": _input_schema(),
        "outputs_schema_definition": _output_schema(),
        "extra": {
            "metadata": _dataset_metadata(),
            "source": "sdk",
        },
    }


def _dataset_update_body() -> dict[str, object]:
    """Exact supported envelope migration for the same Task 4 dataset UUID."""

    return {
        "description": TASK6_GOLDEN_DATASET_DESCRIPTION,
        "inputs_schema_definition": _input_schema(),
        "outputs_schema_definition": _output_schema(),
        "metadata": _dataset_metadata(),
    }


def _desired_example_payload(example: Task6GoldenExample) -> dict[str, object]:
    safe = Task6GoldenExample.model_validate(
        example.model_dump(mode="python", warnings="none")
    )
    return cast(dict[str, object], safe.model_dump(mode="json", warnings="none"))


def _decode_json_body(body: object) -> object:
    if isinstance(body, str):
        encoded = body.encode("utf-8")
    elif isinstance(body, bytes):
        encoded = body
    else:
        raise _Task6GoldenDatasetTransportRejected()
    if not encoded or len(encoded) > _MAX_REQUEST_BODY_BYTES:
        raise _Task6GoldenDatasetTransportRejected()
    try:
        return json.loads(encoded)
    except (UnicodeError, json.JSONDecodeError):
        raise _Task6GoldenDatasetTransportRejected() from None


def _caused_by(exception: BaseException, expected: type[BaseException]) -> bool:
    current: BaseException | None = exception
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        if isinstance(current, expected):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def _http_status_from_exception(exception: BaseException) -> int | None:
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
    method: Literal["GET", "POST", "PATCH", "PUT"],
    status: int,
) -> Task6GoldenDatasetSyncFailureCode:
    if status in (401, 403):
        return "authentication_failed"
    if status in (408, 504):
        return "connection_timeout"
    if status == 429:
        return "rate_limited"
    if status >= 500:
        return "service_unavailable"
    if method in {"POST", "PATCH", "PUT"}:
        return "write_failed"
    return "response_invalid"


def _utc_iso(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise Task6GoldenDatasetSyncError("version_contract_mismatch")
    return value.astimezone(timezone.utc).isoformat()


class _Task6GoldenDatasetOnlySession(Session):
    """Allow only exact Task 6 dataset, example, and version requests."""

    def __init__(
        self,
        manifest: Task6GoldenManifest,
        predecessor: Task4PilotManifest,
    ) -> None:
        super().__init__()
        self.trust_env = False
        self.proxies = {}
        self.__dataset_id: UUID | None = None
        self.__tag_as_of: str | None = None
        self.__allowed_as_of: set[str] = set()
        self.__desired_examples = {
            str(example.id): _desired_example_payload(example)
            for example in manifest.examples
        }
        self.__predecessor_examples = {
            str(example.id): _task4_desired_example_payload(example)
            for example in predecessor.examples
        }

    def authorize_dataset(self, dataset_id: UUID) -> None:
        if self.__dataset_id is not None and self.__dataset_id != dataset_id:
            raise _Task6GoldenDatasetTransportRejected()
        self.__dataset_id = dataset_id

    def authorize_version_readback(self, as_of: datetime) -> None:
        self.__allowed_as_of.add(_utc_iso(as_of))

    def authorize_tag_write(self, as_of: datetime) -> None:
        self.__tag_as_of = _utc_iso(as_of)

    def _dataset_version_suffix(self, path: str) -> str | None:
        if self.__dataset_id is None:
            return None
        prefix = f"/datasets/{self.__dataset_id}/"
        if not path.startswith(prefix):
            return None
        return path.removeprefix(prefix)

    def _allowed_route(self, method: str, path: str) -> bool:
        if path == "/datasets":
            return method in {"GET", "POST"}
        if (
            method == "PATCH"
            and self.__dataset_id is not None
            and path == f"/datasets/{self.__dataset_id}"
        ):
            return True
        if path == "/examples":
            return method in {"GET", "POST"}
        if method == "PATCH" and path.startswith("/examples/"):
            return path.removeprefix("/examples/") in self.__desired_examples
        suffix = self._dataset_version_suffix(path)
        if suffix == "version":
            return method == "GET"
        if suffix == "tags":
            return method == "PUT"
        return False

    def _validate_origin_and_route(self, method: str, url: str) -> None:
        try:
            parsed = urlsplit(url)
            port = parsed.port
        except (TypeError, ValueError):
            raise _Task6GoldenDatasetTransportRejected() from None
        if (
            parsed.scheme != "https"
            or parsed.hostname != "api.smith.langchain.com"
            or port not in (None, 443)
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
            or not self._allowed_route(method, parsed.path)
        ):
            raise _Task6GoldenDatasetTransportRejected()

    def _validate_query(self, method: str, url: str) -> None:
        parsed = urlsplit(url)
        try:
            query = parse_qs(
                parsed.query,
                keep_blank_values=True,
                strict_parsing=True,
            )
        except ValueError:
            raise _Task6GoldenDatasetTransportRejected() from None
        if method in {"POST", "PATCH", "PUT"}:
            if query:
                raise _Task6GoldenDatasetTransportRejected()
            return
        if parsed.path == "/datasets":
            if set(query) != {"limit", "name", "offset"}:
                raise _Task6GoldenDatasetTransportRejected()
            if query["name"] != [TASK6_GOLDEN_DATASET_NAME]:
                raise _Task6GoldenDatasetTransportRejected()
        elif parsed.path == "/examples":
            expected_keys = {
                "dataset",
                "inline_s3_urls",
                "limit",
                "offset",
                "select",
            }
            if "as_of" in query:
                expected_keys.add("as_of")
            if set(query) != expected_keys or self.__dataset_id is None:
                raise _Task6GoldenDatasetTransportRejected()
            if query["dataset"] != [str(self.__dataset_id)]:
                raise _Task6GoldenDatasetTransportRejected()
            if query["inline_s3_urls"] != ["false"]:
                raise _Task6GoldenDatasetTransportRejected()
            if query["select"] != ["attachment_urls", "outputs", "metadata"]:
                raise _Task6GoldenDatasetTransportRejected()
            if "as_of" in query and (
                len(query["as_of"]) != 1
                or query["as_of"][0] not in self.__allowed_as_of
            ):
                raise _Task6GoldenDatasetTransportRejected()
        elif self._dataset_version_suffix(parsed.path) == "version":
            if set(query) != {"tag"} or query["tag"] not in (
                ["latest"],
                [TASK6_GOLDEN_CANDIDATE_TAG],
            ):
                raise _Task6GoldenDatasetTransportRejected()
            return
        else:
            raise _Task6GoldenDatasetTransportRejected()
        if len(query.get("limit", ())) != 1 or len(query.get("offset", ())) != 1:
            raise _Task6GoldenDatasetTransportRejected()
        try:
            limit = int(query["limit"][0])
            offset = int(query["offset"][0])
        except (KeyError, TypeError, ValueError):
            raise _Task6GoldenDatasetTransportRejected() from None
        if limit != _PAGE_SIZE or offset < 0:
            raise _Task6GoldenDatasetTransportRejected()

    def _validate_dataset_body(self, value: object) -> None:
        if value != _dataset_create_body():
            raise _Task6GoldenDatasetTransportRejected()

    def _validate_dataset_update_body(self, value: object) -> None:
        if value != _dataset_update_body():
            raise _Task6GoldenDatasetTransportRejected()

    def _validate_example_body(
        self,
        *,
        method: str,
        path: str,
        value: object,
    ) -> None:
        if type(value) is not dict or self.__dataset_id is None:
            raise _Task6GoldenDatasetTransportRejected()
        payload = cast(dict[str, object], value)
        expected_keys = {"dataset_id", "id", "inputs", "metadata", "outputs"}
        if method == "POST":
            expected_keys.add("created_at")
        if set(payload) != expected_keys:
            raise _Task6GoldenDatasetTransportRejected()
        if payload.get("dataset_id") != str(self.__dataset_id):
            raise _Task6GoldenDatasetTransportRejected()
        example_id = payload.get("id")
        if type(example_id) is not str or example_id not in self.__desired_examples:
            raise _Task6GoldenDatasetTransportRejected()
        if method == "PATCH" and path != f"/examples/{example_id}":
            raise _Task6GoldenDatasetTransportRejected()
        if method == "POST":
            created_at = payload.get("created_at")
            if type(created_at) is not str:
                raise _Task6GoldenDatasetTransportRejected()
            try:
                parsed_created_at = datetime.fromisoformat(
                    created_at.replace("Z", "+00:00")
                )
            except ValueError:
                raise _Task6GoldenDatasetTransportRejected() from None
            if (
                parsed_created_at.tzinfo is None
                or parsed_created_at.utcoffset() is None
            ):
                raise _Task6GoldenDatasetTransportRejected()
        desired = self.__desired_examples[example_id]
        if any(
            payload.get(key) != desired[key]
            for key in ("id", "inputs", "outputs", "metadata")
        ):
            raise _Task6GoldenDatasetTransportRejected()

    def _validate_tag_body(self, value: object) -> None:
        if (
            self.__tag_as_of is None
            or value
            != {
                "as_of": self.__tag_as_of,
                "tag": TASK6_GOLDEN_CANDIDATE_TAG,
            }
        ):
            raise _Task6GoldenDatasetTransportRejected()

    def _validate_prepared(self, request: PreparedRequest) -> None:
        method = request.method.upper() if request.method else ""
        url = request.url or ""
        self._validate_origin_and_route(method, url)
        self._validate_query(method, url)
        path = urlsplit(url).path
        if method == "GET":
            if request.body not in (None, b"", ""):
                raise _Task6GoldenDatasetTransportRejected()
            return
        content_type = request.headers.get("Content-Type", "").split(";", 1)[0]
        if content_type != "application/json":
            raise _Task6GoldenDatasetTransportRejected()
        value = _decode_json_body(request.body)
        if path == "/datasets":
            self._validate_dataset_body(value)
        elif (
            method == "PATCH"
            and self.__dataset_id is not None
            and path == f"/datasets/{self.__dataset_id}"
        ):
            self._validate_dataset_update_body(value)
        elif path == "/examples" or path.startswith("/examples/"):
            self._validate_example_body(method=method, path=path, value=value)
        elif self._dataset_version_suffix(path) == "tags":
            self._validate_tag_body(value)
        else:
            raise _Task6GoldenDatasetTransportRejected()

    def request(self, method: str, url: str, **kwargs: object) -> Response:
        upper_method = method.upper()
        self._validate_origin_and_route(upper_method, url)
        if urlsplit(url).query:
            raise _Task6GoldenDatasetTransportRejected()
        if kwargs.get("files") is not None or kwargs.get("json") is not None:
            raise _Task6GoldenDatasetTransportRejected()
        kwargs["allow_redirects"] = False
        return super().request(upper_method, url, **kwargs)

    def send(self, request: PreparedRequest, **kwargs: object) -> Response:
        self._validate_prepared(request)
        if kwargs.get("allow_redirects") is not False:
            raise _Task6GoldenDatasetTransportRejected()
        proxies = kwargs.get("proxies")
        if proxies not in (None, {}):
            raise _Task6GoldenDatasetTransportRejected()
        if kwargs.get("verify", True) is not True or kwargs.get("cert") is not None:
            raise _Task6GoldenDatasetTransportRejected()
        return super().send(request, **kwargs)


def _task6_dataset_contract_matches(raw: object) -> tuple[bool, UUID | None]:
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
        record.get("name") == TASK6_GOLDEN_DATASET_NAME
        and record.get("description") == TASK6_GOLDEN_DATASET_DESCRIPTION
        and record.get("data_type") == "kv"
        and input_schema == _input_schema()
        and output_schema == _output_schema()
        and metadata_matches
    )
    return matches, dataset_id


class _Task6GoldenDatasetGateway:
    """Own the only client capable of Task 6 dataset/version traffic."""

    __slots__ = ("__client", "__closed", "__session")

    def __init__(
        self,
        *,
        settings: LangSmithEvalSettings,
        manifest: Task6GoldenManifest,
        predecessor: Task4PilotManifest,
    ) -> None:
        try:
            validated = validate_langsmith_eval_settings(settings)
            safe_manifest = Task6GoldenManifest.model_validate(
                manifest.model_dump(mode="python", warnings="none")
            )
            safe_predecessor = Task4PilotManifest.model_validate(
                predecessor.model_dump(mode="python", warnings="none")
            )
        except (AttributeError, TypeError, ValueError, ValidationError):
            raise Task6GoldenDatasetSyncError("configuration_invalid") from None
        if validated.api_url != LANGSMITH_EVALUATION_API_URL:
            raise Task6GoldenDatasetSyncError("configuration_invalid")
        session = _Task6GoldenDatasetOnlySession(safe_manifest, safe_predecessor)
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
            raise Task6GoldenDatasetSyncError("configuration_invalid") from None
        self.__session = session
        self.__client = client
        self.__closed = False

    def _request_json(
        self,
        method: Literal["GET", "POST", "PATCH", "PUT"],
        path: str,
        *,
        params: dict[str, object] | None = None,
        body: dict[str, object] | None = None,
        allow_not_found: bool = False,
        expect_json: bool = True,
    ) -> object | None:
        if self.__closed:
            raise Task6GoldenDatasetSyncError("configuration_invalid")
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
                if allow_not_found and response.status_code == 404:
                    return None
                response.raise_for_status()
                return response.json() if expect_json else None
        except _Task6GoldenDatasetTransportRejected:
            raise Task6GoldenDatasetSyncError("transport_rejected") from None
        except LangSmithAuthError:
            raise Task6GoldenDatasetSyncError("authentication_failed") from None
        except (LangSmithRequestTimeout, Timeout):
            raise Task6GoldenDatasetSyncError("connection_timeout") from None
        except LangSmithConnectionError as exc:
            code: Task6GoldenDatasetSyncFailureCode = (
                "connection_timeout"
                if _caused_by(exc, Timeout)
                else "connection_failed"
            )
            raise Task6GoldenDatasetSyncError(code) from None
        except RequestsConnectionError as exc:
            code = (
                "connection_timeout"
                if _caused_by(exc, Timeout)
                else "connection_failed"
            )
            raise Task6GoldenDatasetSyncError(code) from None
        except LangSmithRateLimitError:
            raise Task6GoldenDatasetSyncError("rate_limited") from None
        except LangSmithNotFoundError:
            if allow_not_found:
                return None
            raise Task6GoldenDatasetSyncError("response_invalid") from None
        except HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else 0
            raise Task6GoldenDatasetSyncError(
                _http_failure_code(method=method, status=status)
            ) from None
        except LangSmithError as exc:
            if _caused_by(exc, _Task6GoldenDatasetTransportRejected):
                code = "transport_rejected"
            elif (status := _http_status_from_exception(exc)) is not None:
                code = _http_failure_code(method=method, status=status)
            elif _caused_by(exc, Timeout):
                code = "connection_timeout"
            else:
                code = "service_unavailable"
            raise Task6GoldenDatasetSyncError(code) from None
        except (ValueError, TypeError):
            raise Task6GoldenDatasetSyncError("response_invalid") from None
        except Exception:
            raise Task6GoldenDatasetSyncError("service_unavailable") from None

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
                raise Task6GoldenDatasetSyncError("response_invalid")
            page = cast(list[object], payload)
            rows.extend(page)
            if len(rows) > _MAX_RESPONSE_ROWS:
                raise Task6GoldenDatasetSyncError("response_invalid")
            if len(page) < _PAGE_SIZE:
                return rows
            offset += len(page)

    def list_named_datasets(self) -> list[object]:
        return self._list_pages(
            "/datasets",
            fixed_params={"name": TASK6_GOLDEN_DATASET_NAME},
        )

    def create_dataset(self) -> None:
        self._request_json(
            "POST",
            "/datasets",
            body=_dataset_create_body(),
            expect_json=False,
        )

    def update_dataset_contract(self, dataset_id: UUID) -> None:
        self.authorize_dataset(dataset_id)
        self._request_json(
            "PATCH",
            f"/datasets/{dataset_id}",
            body=_dataset_update_body(),
            expect_json=False,
        )

    def authorize_dataset(self, dataset_id: UUID) -> None:
        self.__session.authorize_dataset(dataset_id)

    def list_examples(
        self,
        dataset_id: UUID,
        *,
        as_of: datetime | None = None,
    ) -> list[object]:
        self.authorize_dataset(dataset_id)
        fixed_params: dict[str, object] = {
            "dataset": str(dataset_id),
            "inline_s3_urls": "false",
            "select": ["attachment_urls", "outputs", "metadata"],
        }
        if as_of is not None:
            self.__session.authorize_version_readback(as_of)
            fixed_params["as_of"] = _utc_iso(as_of)
        return self._list_pages("/examples", fixed_params=fixed_params)

    def create_example(self, dataset_id: UUID, example: Task6GoldenExample) -> None:
        desired = _desired_example_payload(example)
        body = {
            **desired,
            "dataset_id": str(dataset_id),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.authorize_dataset(dataset_id)
        self._request_json(
            "POST",
            "/examples",
            body=body,
            expect_json=False,
        )

    def update_example(self, dataset_id: UUID, example: Task6GoldenExample) -> None:
        desired = _desired_example_payload(example)
        body = {**desired, "dataset_id": str(dataset_id)}
        self.authorize_dataset(dataset_id)
        self._request_json(
            "PATCH",
            f"/examples/{example.id}",
            body=body,
            expect_json=False,
        )

    def read_version(
        self,
        dataset_id: UUID,
        *,
        tag: Literal[
            "latest",
            "week4-tool-path-approved-candidate-v1",
        ],
        allow_not_found: bool = False,
    ) -> tuple[datetime, tuple[str, ...]] | None:
        self.authorize_dataset(dataset_id)
        payload = self._request_json(
            "GET",
            f"/datasets/{dataset_id}/version",
            params={"tag": tag},
            allow_not_found=allow_not_found,
        )
        if payload is None:
            return None
        return _parse_version(payload)

    def create_version_tag(self, dataset_id: UUID, *, as_of: datetime) -> None:
        self.authorize_dataset(dataset_id)
        self.__session.authorize_tag_write(as_of)
        self._request_json(
            "PUT",
            f"/datasets/{dataset_id}/tags",
            body={
                "as_of": _utc_iso(as_of),
                "tag": TASK6_GOLDEN_CANDIDATE_TAG,
            },
            expect_json=False,
        )

    def close(self) -> None:
        if self.__closed:
            return
        self.__closed = True
        try:
            self.__client.close(timeout=0)
        except Exception:
            pass


def _parse_version(raw: object) -> tuple[datetime, tuple[str, ...]]:
    if type(raw) is not dict:
        raise Task6GoldenDatasetSyncError("version_contract_mismatch")
    record = cast(dict[str, object], raw)
    if set(record) != {"as_of", "tags"}:
        raise Task6GoldenDatasetSyncError("version_contract_mismatch")
    raw_as_of = record["as_of"]
    raw_tags = record["tags"]
    if type(raw_as_of) is not str or (
        raw_tags is not None and type(raw_tags) is not list
    ):
        raise Task6GoldenDatasetSyncError("version_contract_mismatch")
    if raw_tags is None:
        raw_tags = []
    if any(type(tag) is not str for tag in raw_tags) or len(set(raw_tags)) != len(
        raw_tags
    ):
        raise Task6GoldenDatasetSyncError("version_contract_mismatch")
    try:
        as_of = datetime.fromisoformat(raw_as_of.replace("Z", "+00:00"))
    except ValueError:
        raise Task6GoldenDatasetSyncError("version_contract_mismatch") from None
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise Task6GoldenDatasetSyncError("version_contract_mismatch")
    return as_of.astimezone(timezone.utc), tuple(raw_tags)


def _resolve_dataset(
    gateway: _Task6GoldenDatasetGateway,
) -> tuple[UUID, bool, bool]:
    datasets = gateway.list_named_datasets()
    if len(datasets) > 1:
        raise Task6GoldenDatasetSyncError("dataset_contract_mismatch")
    created = not datasets
    if created:
        gateway.create_dataset()
        datasets = gateway.list_named_datasets()
    if len(datasets) != 1:
        raise Task6GoldenDatasetSyncError("verification_failed")

    task6_matches, task6_id = _task6_dataset_contract_matches(datasets[0])
    task4_matches, task4_id = _task4_dataset_contract_matches(datasets[0])
    if task6_matches and task6_id is not None:
        dataset_id = task6_id
        needs_contract_upgrade = False
    elif not created and task4_matches and task4_id is not None:
        dataset_id = task4_id
        needs_contract_upgrade = True
    else:
        raise Task6GoldenDatasetSyncError("dataset_contract_mismatch")
    gateway.authorize_dataset(dataset_id)
    return dataset_id, created, needs_contract_upgrade


def _upgrade_and_verify_dataset_contract(
    gateway: _Task6GoldenDatasetGateway,
    *,
    dataset_id: UUID,
) -> None:
    """Migrate and read back the Task 6 envelope before any example write."""

    gateway.update_dataset_contract(dataset_id)
    datasets = gateway.list_named_datasets()
    if len(datasets) != 1:
        raise Task6GoldenDatasetSyncError("verification_failed")
    matches, observed_id = _task6_dataset_contract_matches(datasets[0])
    if not matches or observed_id != dataset_id:
        raise Task6GoldenDatasetSyncError("verification_failed")


def _normalized_remote_example_metadata(value: object) -> dict[str, object] | None:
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


def _task6_example_matches(
    row: Mapping[str, object],
    desired: Task6GoldenExample,
) -> bool:
    payload = _desired_example_payload(desired)
    return (
        row.get("inputs") == payload["inputs"]
        and row.get("outputs") == payload["outputs"]
        and _normalized_remote_example_metadata(row.get("metadata"))
        == payload["metadata"]
    )


def _task4_example_matches(
    row: Mapping[str, object],
    predecessor: Task4PilotExample,
) -> bool:
    payload = _task4_desired_example_payload(predecessor)
    return (
        row.get("inputs") == payload["inputs"]
        and row.get("outputs") == payload["outputs"]
        and _normalized_remote_example_metadata(row.get("metadata"))
        == payload["metadata"]
    )


def _index_migration_examples(
    rows: list[object],
    *,
    dataset_id: UUID,
    desired: Mapping[UUID, Task6GoldenExample],
    predecessor: Mapping[UUID, Task4PilotExample],
) -> dict[UUID, dict[str, object]]:
    indexed: dict[UUID, dict[str, object]] = {}
    for raw in rows:
        if type(raw) is not dict:
            raise Task6GoldenDatasetSyncError("response_invalid")
        row = cast(dict[str, object], raw)
        try:
            example_id = UUID(str(row["id"]))
            observed_dataset_id = UUID(str(row["dataset_id"]))
        except (KeyError, TypeError, ValueError):
            raise Task6GoldenDatasetSyncError("response_invalid") from None
        if example_id in indexed:
            raise Task6GoldenDatasetSyncError("example_set_mismatch")
        if example_id not in desired or observed_dataset_id != dataset_id:
            raise Task6GoldenDatasetSyncError("example_set_mismatch")
        if (
            row.get("source_run_id") is not None
            or row.get("attachment_urls") not in (None, {})
            or row.get("attachments") not in (None, {})
        ):
            raise Task6GoldenDatasetSyncError("example_set_mismatch")
        desired_payload = _desired_example_payload(desired[example_id])
        if row.get("inputs") != desired_payload["inputs"]:
            raise Task6GoldenDatasetSyncError("example_set_mismatch")
        metadata = _normalized_remote_example_metadata(row.get("metadata"))
        if metadata is None:
            raise Task6GoldenDatasetSyncError("example_set_mismatch")
        task6_owned = metadata.get("synchronization_owner") == _DATASET_SYNC_OWNER
        legacy = predecessor.get(example_id)
        exact_legacy = legacy is not None and _task4_example_matches(row, legacy)
        if not task6_owned and not exact_legacy:
            raise Task6GoldenDatasetSyncError("example_set_mismatch")
        indexed[example_id] = row
    return indexed


def _verify_exact_examples(
    rows: list[object],
    *,
    dataset_id: UUID,
    desired: Mapping[UUID, Task6GoldenExample],
) -> None:
    indexed = _index_migration_examples(
        rows,
        dataset_id=dataset_id,
        desired=desired,
        predecessor={},
    )
    if set(indexed) != set(desired) or len(indexed) != 40:
        raise Task6GoldenDatasetSyncError("verification_failed")
    if any(
        not _task6_example_matches(indexed[example_id], example)
        for example_id, example in desired.items()
    ):
        raise Task6GoldenDatasetSyncError("verification_failed")


def _verify_tagged_version(
    gateway: _Task6GoldenDatasetGateway,
    *,
    dataset_id: UUID,
    desired: Mapping[UUID, Task6GoldenExample],
    version: tuple[datetime, tuple[str, ...]],
) -> datetime:
    as_of, tags = version
    if TASK6_GOLDEN_CANDIDATE_TAG not in tags:
        raise Task6GoldenDatasetSyncError("version_contract_mismatch")
    rows = gateway.list_examples(dataset_id, as_of=as_of)
    _verify_exact_examples(rows, dataset_id=dataset_id, desired=desired)
    return as_of


def synchronize_task6_golden_candidate(
    *,
    settings: LangSmithEvalSettings,
    manifest: Task6GoldenManifest,
) -> Task6GoldenDatasetSyncReceipt:
    """Reconcile and verify the reviewed mapping under its immutable version tag."""

    if type(manifest) is not Task6GoldenManifest:
        raise Task6GoldenDatasetSyncError("configuration_invalid")
    try:
        safe_manifest = Task6GoldenManifest.model_validate(
            manifest.model_dump(mode="python", warnings="none")
        )
        predecessor_manifest = load_task4_pilot_manifest()
        gateway = _Task6GoldenDatasetGateway(
            settings=settings,
            manifest=safe_manifest,
            predecessor=predecessor_manifest,
        )
    except Task6GoldenDatasetSyncError:
        raise
    except (LangSmithEvalConfigurationError, AttributeError, TypeError, ValueError):
        raise Task6GoldenDatasetSyncError("configuration_invalid") from None

    try:
        (
            dataset_id,
            dataset_created,
            needs_contract_upgrade,
        ) = _resolve_dataset(gateway)
        desired = {example.id: example for example in safe_manifest.examples}
        predecessor = {
            example.id: example for example in predecessor_manifest.examples
        }

        existing_version = gateway.read_version(
            dataset_id,
            tag=TASK6_GOLDEN_CANDIDATE_TAG,
            allow_not_found=True,
        )
        if existing_version is not None:
            version_as_of = _verify_tagged_version(
                gateway,
                dataset_id=dataset_id,
                desired=desired,
                version=existing_version,
            )
            if needs_contract_upgrade:
                current_rows = gateway.list_examples(dataset_id)
                _index_migration_examples(
                    current_rows,
                    dataset_id=dataset_id,
                    desired=desired,
                    predecessor=predecessor,
                )
                _upgrade_and_verify_dataset_contract(
                    gateway,
                    dataset_id=dataset_id,
                )
            return Task6GoldenDatasetSyncReceipt(
                dataset_id=dataset_id,
                dataset_created=dataset_created,
                version_as_of=version_as_of,
                version_tag_created=False,
                examples_created=0,
                examples_updated=0,
                examples_unchanged=40,
            )

        rows = gateway.list_examples(dataset_id)
        indexed = _index_migration_examples(
            rows,
            dataset_id=dataset_id,
            desired=desired,
            predecessor=predecessor,
        )
        if needs_contract_upgrade:
            _upgrade_and_verify_dataset_contract(
                gateway,
                dataset_id=dataset_id,
            )
            rows = gateway.list_examples(dataset_id)
            indexed = _index_migration_examples(
                rows,
                dataset_id=dataset_id,
                desired=desired,
                predecessor=predecessor,
            )

        created_count = 0
        updated_count = 0
        unchanged_count = 0
        for example in safe_manifest.examples:
            existing = indexed.get(example.id)
            if existing is None:
                gateway.create_example(dataset_id, example)
                created_count += 1
            elif _task6_example_matches(existing, example):
                unchanged_count += 1
            else:
                gateway.update_example(dataset_id, example)
                updated_count += 1

        latest_rows = gateway.list_examples(dataset_id)
        _verify_exact_examples(
            latest_rows,
            dataset_id=dataset_id,
            desired=desired,
        )
        latest = gateway.read_version(dataset_id, tag="latest")
        if latest is None:
            raise Task6GoldenDatasetSyncError("version_contract_mismatch")
        latest_as_of, _ = latest
        latest_version_rows = gateway.list_examples(dataset_id, as_of=latest_as_of)
        _verify_exact_examples(
            latest_version_rows,
            dataset_id=dataset_id,
            desired=desired,
        )

        # LangSmith tag lookup and tag creation are separate operations.  Recheck
        # immediately before PUT to narrow the race and preserve a candidate that
        # is already visible.  This remains best-effort: without create-if-absent
        # or conditional PUT semantics, a tag created after this GET could still
        # be overwritten.  Post-PUT readback proves the final target only.
        raced_version = gateway.read_version(
            dataset_id,
            tag=TASK6_GOLDEN_CANDIDATE_TAG,
            allow_not_found=True,
        )
        if raced_version is not None:
            version_as_of = _verify_tagged_version(
                gateway,
                dataset_id=dataset_id,
                desired=desired,
                version=raced_version,
            )
            return Task6GoldenDatasetSyncReceipt(
                dataset_id=dataset_id,
                dataset_created=dataset_created,
                version_as_of=version_as_of,
                version_tag_created=False,
                examples_created=created_count,
                examples_updated=updated_count,
                examples_unchanged=unchanged_count,
            )

        gateway.create_version_tag(dataset_id, as_of=latest_as_of)
        tagged = gateway.read_version(
            dataset_id,
            tag=TASK6_GOLDEN_CANDIDATE_TAG,
        )
        if tagged is None or tagged[0] != latest_as_of:
            raise Task6GoldenDatasetSyncError("version_contract_mismatch")
        version_as_of = _verify_tagged_version(
            gateway,
            dataset_id=dataset_id,
            desired=desired,
            version=tagged,
        )
        return Task6GoldenDatasetSyncReceipt(
            dataset_id=dataset_id,
            dataset_created=dataset_created,
            version_as_of=version_as_of,
            version_tag_created=True,
            examples_created=created_count,
            examples_updated=updated_count,
            examples_unchanged=unchanged_count,
        )
    finally:
        gateway.close()


def synchronize_task6_golden_dataset(
    *,
    settings: LangSmithEvalSettings,
    manifest: Task6GoldenManifest,
) -> Task6GoldenDatasetSyncReceipt:
    """Compatibility alias for the candidate-version synchronization boundary."""

    return synchronize_task6_golden_candidate(settings=settings, manifest=manifest)


__all__ = [
    "TASK6_GOLDEN_CANDIDATE_TAG",
    "Task6GoldenDatasetSyncError",
    "Task6GoldenDatasetSyncReceipt",
    "synchronize_task6_golden_candidate",
    "synchronize_task6_golden_dataset",
]
