"""Build a write-blocked LangSmith client for explicit synthetic evaluations.

Task 1 establishes only configuration, authentication diagnostics, and a
scoped authorization boundary. It does not create a dataset, project, trace,
experiment, annotation queue, or feedback record.
"""

from __future__ import annotations

import hmac
import io
import os
import stat
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Final, Literal, Self
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from langsmith import Client, tracing_context
from langsmith.utils import (
    LangSmithAuthError,
    LangSmithConnectionError,
    LangSmithError,
    LangSmithRateLimitError,
    LangSmithRequestTimeout,
    LangSmithUserError,
)
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError, field_validator
from requests import Session
from requests.structures import CaseInsensitiveDict
from urllib3.util import Retry

from financial_reviewer.foundation.config import (
    SYNTHETIC_EVALUATION_LANGSMITH_PROJECT,
    UnsafeRuntimeConfigurationError,
    _authorize_synthetic_evaluation_tracing,
    ensure_cloud_tracing_disabled,
)


LANGSMITH_EVALUATION_API_URL: Final[str] = "https://api.smith.langchain.com"
"""Pinned US LangSmith endpoint approved for the Week 4 synthetic evaluation."""

DEFAULT_LANGSMITH_DOTENV_PATH: Final[Path] = (
    Path(__file__).resolve().parents[2] / ".env"
)
"""Repository-local credential file read only by evaluation commands."""

_CLIENT_TIMEOUT_MS: Final[tuple[int, int]] = (5_000, 15_000)
_TASK1_TRACING_SAMPLING_RATE: Final[float] = 0.0
_DOTENV_MAX_BYTES: Final[int] = 16_384
_DOCTOR_DOTENV_KEYS: Final[frozenset[str]] = frozenset(
    {"LANGSMITH_API_KEY", "LANGSMITH_WORKSPACE_ID"}
)

_FORBIDDEN_LANGSMITH_ROUTING_VARIABLES: Final[tuple[str, ...]] = (
    "LANGSMITH_RUNS_ENDPOINTS",
    "LANGCHAIN_RUNS_ENDPOINTS",
    "LANGSMITH_PROJECT",
    "LANGCHAIN_PROJECT",
    "LANGCHAIN_ENDPOINT",
    "LANGCHAIN_API_KEY",
    "LANGCHAIN_WORKSPACE_ID",
    "LANGCHAIN_TRACING_SAMPLING_RATE",
    "LANGSMITH_TRACING_SAMPLING_RATE",
    "LANGSMITH_TRACING_MODE",
    "LANGSMITH_OTEL_ENABLED",
    "LANGSMITH_USE_PYO3_CLIENT",
    "LANGCHAIN_USE_PYO3_CLIENT",
    "LANGSMITH_FAILED_TRACES_DIR",
    "LANGSMITH_FAILED_TRACES_MAX_MB",
)
_RUNTIME_FACTORY_MARKER: Final[object] = object()

ConfigurationFailureCode = Literal[
    "configuration_missing",
    "configuration_invalid",
]
DoctorStatus = Literal[
    "ready",
    "configuration_missing",
    "configuration_invalid",
    "authentication_failed",
    "connection_failed",
    "connection_timeout",
    "rate_limited",
    "service_unavailable",
]


class LangSmithEvalConfigurationError(RuntimeError):
    """A fixed-code configuration failure that never contains input values."""

    def __init__(self, code: ConfigurationFailureCode) -> None:
        self.code = code
        super().__init__(code)


class _Task1ReadOnlyTransportError(RuntimeError):
    """Fixed-message rejection raised before an unapproved request is dispatched."""

    def __init__(self) -> None:
        super().__init__("task1_read_only_transport_rejected_request")


def _normalized_headers(headers: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    """Normalize a request header mapping for exact sealed-state comparison."""

    return tuple(
        sorted((str(name).casefold(), str(value)) for name, value in headers.items())
    )


class _Task1ReadOnlySession(Session):
    """Permit only the doctor's single pinned, body-free project-list read."""

    def __init__(self) -> None:
        super().__init__()
        self.trust_env = False
        self.__sealed_headers: tuple[tuple[str, str], ...] | None = None
        self.__sealed_session_headers: tuple[tuple[str, str], ...] | None = None
        self.__sealed_adapters: tuple[tuple[str, object], ...] | None = None

    def seal(self, client_headers: Mapping[str, object]) -> None:
        """Seal the exact SDK/session headers and mounted transport adapters once."""

        if self.__sealed_headers is not None:
            raise _Task1ReadOnlyTransportError()
        merged = CaseInsensitiveDict(self.headers)
        merged.update(client_headers)
        self.__sealed_headers = _normalized_headers(merged)
        self.__sealed_session_headers = _normalized_headers(self.headers)
        self.__sealed_adapters = tuple(self.adapters.items())

    def is_sealed_for(self, client_headers: Mapping[str, object]) -> bool:
        """Return whether every mutable session control still matches the seal."""

        if (
            self.__sealed_headers is None
            or self.__sealed_session_headers is None
            or self.__sealed_adapters is None
        ):
            return False
        merged = CaseInsensitiveDict(self.headers)
        merged.update(client_headers)
        return (
            _normalized_headers(merged) == self.__sealed_headers
            and _normalized_headers(self.headers) == self.__sealed_session_headers
            and len(self.adapters) == len(self.__sealed_adapters)
            and all(
                self.adapters.get(prefix) is adapter
                for prefix, adapter in self.__sealed_adapters
            )
            and self.trust_env is False
            and self.proxies == {}
            and self.params == {}
            and self.auth is None
            and self.cert is None
            and self.verify is True
            and not self.cookies
            and self.hooks == {"response": []}
            and "request" not in self.__dict__
            and "send" not in self.__dict__
        )

    def request(self, method: str, url: str, **kwargs: object):
        """Reject every request shape except the doctor's bounded project read."""

        if (
            not self.is_sealed_for(kwargs.get("headers", {}))
            or method.upper() != "GET"
            or not _is_pinned_sessions_url(url, require_query=False)
            or kwargs.get("params") != {"limit": 1, "offset": 0}
            or kwargs.get("data") is not None
            or kwargs.get("json") is not None
            or kwargs.get("files") is not None
        ):
            raise _Task1ReadOnlyTransportError()
        kwargs["allow_redirects"] = False
        return super().request(method, url, **kwargs)

    def send(self, request, **kwargs: object):
        """Recheck the fully prepared request immediately before adapter dispatch."""

        if (
            not self.is_sealed_for(request.headers)
            or request.method != "GET"
            or not _is_pinned_sessions_url(request.url, require_query=True)
            or request.body is not None
            or kwargs.get("allow_redirects") is not False
            or kwargs.get("stream") is not False
            or kwargs.get("verify") is not True
            or kwargs.get("cert") is not None
            or bool(kwargs.get("proxies"))
            or kwargs.get("timeout") != (5.0, 15.0)
        ):
            raise _Task1ReadOnlyTransportError()
        return super().send(request, **kwargs)


_TASK1_SESSION_REQUEST = _Task1ReadOnlySession.request
_TASK1_SESSION_SEND = _Task1ReadOnlySession.send


def _is_pinned_sessions_url(url: object, *, require_query: bool) -> bool:
    """Allow only the fixed US endpoint and the doctor's exact bounded query."""

    if not isinstance(url, str):
        return False
    try:
        parsed = urlsplit(url)
        query = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)
        port = parsed.port
    except (TypeError, ValueError):
        return False
    if (
        parsed.scheme != "https"
        or parsed.hostname != "api.smith.langchain.com"
        or port is not None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path != "/sessions"
        or parsed.fragment
    ):
        return False
    if require_query:
        return query == {"limit": ["1"], "offset": ["0"]}
    return not parsed.query


class LangSmithEvalSettings(BaseModel):
    """Immutable, secret-safe settings for the single approved destination."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        revalidate_instances="always",
    )

    api_key: SecretStr
    workspace_id: UUID | None = None
    api_url: Literal["https://api.smith.langchain.com"] = (
        LANGSMITH_EVALUATION_API_URL
    )
    project_name: Literal["financial-reviewer-week4-evals"] = (
        SYNTHETIC_EVALUATION_LANGSMITH_PROJECT
    )

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, value: SecretStr) -> SecretStr:
        """Reject empty or unreasonable secrets without rendering their value."""

        secret = value.get_secret_value().strip()
        if not secret or len(secret) > 4_096:
            raise ValueError("a valid LangSmith API key is required")
        return SecretStr(secret)

    @classmethod
    def from_environment(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> Self:
        """Read only the approved environment names; never load a dotenv file."""

        source = os.environ if environ is None else environ
        try:
            ensure_cloud_tracing_disabled(source)
        except UnsafeRuntimeConfigurationError:
            raise LangSmithEvalConfigurationError("configuration_invalid") from None

        if any(
            source.get(name, "").strip()
            for name in _FORBIDDEN_LANGSMITH_ROUTING_VARIABLES
        ):
            raise LangSmithEvalConfigurationError("configuration_invalid")

        api_key = source.get("LANGSMITH_API_KEY", "").strip()
        if not api_key:
            raise LangSmithEvalConfigurationError("configuration_missing")

        endpoint = source.get(
            "LANGSMITH_ENDPOINT",
            LANGSMITH_EVALUATION_API_URL,
        ).strip()
        workspace = source.get("LANGSMITH_WORKSPACE_ID", "").strip()
        try:
            return cls.model_validate(
                {
                    "api_key": api_key,
                    "api_url": endpoint,
                    "project_name": SYNTHETIC_EVALUATION_LANGSMITH_PROJECT,
                    "workspace_id": workspace or None,
                }
            )
        except (TypeError, ValueError, ValidationError):
            raise LangSmithEvalConfigurationError("configuration_invalid") from None


def _parse_doctor_dotenv(path: Path) -> dict[str, str]:
    """Read only the two approved credentials from a private local dotenv file."""

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        return {}
    except OSError:
        raise LangSmithEvalConfigurationError("configuration_invalid") from None

    try:
        file_stat = os.fstat(descriptor)
        if (
            not stat.S_ISREG(file_stat.st_mode)
            or file_stat.st_uid != os.getuid()
            or stat.S_IMODE(file_stat.st_mode) & 0o077
            or file_stat.st_size > _DOTENV_MAX_BYTES
        ):
            raise LangSmithEvalConfigurationError("configuration_invalid")
        chunks: list[bytes] = []
        bytes_read = 0
        while bytes_read <= _DOTENV_MAX_BYTES:
            chunk = os.read(
                descriptor,
                min(4_096, _DOTENV_MAX_BYTES + 1 - bytes_read),
            )
            if not chunk:
                break
            chunks.append(chunk)
            bytes_read += len(chunk)
        if bytes_read > _DOTENV_MAX_BYTES:
            raise LangSmithEvalConfigurationError("configuration_invalid")
        contents = b"".join(chunks).decode("utf-8")
    except LangSmithEvalConfigurationError:
        raise
    except (OSError, UnicodeError):
        raise LangSmithEvalConfigurationError("configuration_invalid") from None
    finally:
        os.close(descriptor)

    parsed: dict[str, str] = {}
    for line_number, raw_line in enumerate(contents.splitlines(), start=1):
        line = (
            raw_line.lstrip("\ufeff").strip()
            if line_number == 1
            else raw_line.strip()
        )
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").lstrip()
        name, separator, raw_value = line.partition("=")
        name = name.strip()
        if name not in _DOCTOR_DOTENV_KEYS:
            continue
        if not separator or name in parsed:
            raise LangSmithEvalConfigurationError("configuration_invalid")

        value = raw_value.strip()
        if value[:1] in {"'", '"'}:
            quote = value[0]
            if len(value) < 2 or value[-1] != quote:
                raise LangSmithEvalConfigurationError("configuration_invalid")
            value = value[1:-1]
        elif any(character.isspace() for character in value):
            raise LangSmithEvalConfigurationError("configuration_invalid")
        parsed[name] = value
    return parsed


def _doctor_environment(environ: Mapping[str, str] | None) -> Mapping[str, str]:
    """Merge private dotenv credentials without changing the process environment."""

    if environ is not None:
        return environ
    source = dict(os.environ)
    for name, value in _parse_doctor_dotenv(DEFAULT_LANGSMITH_DOTENV_PATH).items():
        source.setdefault(name, value)
    return source


def load_langsmith_eval_settings(
    environ: Mapping[str, str] | None = None,
) -> LangSmithEvalSettings:
    """Load the two approved credentials without mutating process state.

    The same secure dotenv parser backs the read-only doctor and the explicit
    Task 2 exporter. Supplying ``environ`` remains useful for deterministic
    tests and deliberately bypasses filesystem loading.
    """

    return LangSmithEvalSettings.from_environment(_doctor_environment(environ))


def _deny_all_trace_content(value: dict) -> dict:
    """Drop Task 1 trace content while preserving only a fixed error marker.

    LangSmith 0.11.2 falls back to an original traceback when an anonymizer
    removes an existing ``error`` key. Keeping the key with a constant value
    prevents that fallback without retaining the exception text.
    """

    if isinstance(value, dict) and "error" in value:
        return {"error": "sanitized_evaluation_error"}
    return {}


class _Task1NoNetworkTraceClient:
    """LangSmith-compatible sink that discards spans and owns no transport."""

    __slots__ = ()

    def create_run(self, *args: object, **kwargs: object) -> None:
        """Discard a Task 1 run start without retaining any supplied content."""

    def update_run(self, *args: object, **kwargs: object) -> None:
        """Discard a Task 1 run update without retaining any supplied content."""


_TASK1_TRACE_CREATE_RUN = _Task1NoNetworkTraceClient.create_run
_TASK1_TRACE_UPDATE_RUN = _Task1NoNetworkTraceClient.update_run


class LangSmithEvalRuntime:
    """Opaque holder for the only client accepted by the eval boundary."""

    __slots__ = (
        "__closed",
        "__doctor_client",
        "__factory_marker",
        "__settings",
        "__trace_client",
    )

    def __init__(
        self,
        *,
        settings: LangSmithEvalSettings,
        doctor_client: Client,
        factory_marker: object,
    ) -> None:
        if factory_marker is not _RUNTIME_FACTORY_MARKER:
            raise LangSmithEvalConfigurationError("configuration_invalid")
        self.__settings = settings
        self.__doctor_client = doctor_client
        self.__trace_client = _Task1NoNetworkTraceClient()
        self.__factory_marker = factory_marker
        self.__closed = False

    @property
    def settings(self) -> LangSmithEvalSettings:
        """Return the immutable, secret-masked destination settings."""

        return self.__settings

    def _client_is_safe(self, candidate: object) -> bool:
        """Re-attest mutable SDK state each time authorization is evaluated."""

        return (
            self.__factory_marker is _RUNTIME_FACTORY_MARKER
            and not self.__closed
            and candidate is self.__trace_client
            and type(candidate) is _Task1NoNetworkTraceClient
            and type(candidate).create_run is _TASK1_TRACE_CREATE_RUN
            and type(candidate).update_run is _TASK1_TRACE_UPDATE_RUN
            and not hasattr(candidate, "__dict__")
        )

    def _authorized_client(self) -> object:
        """Return only the immutable, no-network Task 1 trace sink."""

        if not self._client_is_safe(self.__trace_client):
            raise LangSmithEvalConfigurationError("configuration_invalid")
        return self.__trace_client

    def _doctor_list_one_project(self) -> None:
        """Force one read without exposing the client outside this module."""

        if not _doctor_client_matches_settings(
            self.__doctor_client,
            self.__settings,
        ):
            raise LangSmithEvalConfigurationError("configuration_invalid")
        next(self.__doctor_client.list_projects(limit=1), None)

    def close(self) -> None:
        """Close the SDK session without waiting for trace work to drain."""

        if self.__closed:
            return
        self.__closed = True
        try:
            self.__doctor_client.close(timeout=0)
        except Exception:
            # Doctor output has a closed error vocabulary and must never copy an
            # SDK exception, credential, or account detail to stdout/stderr.
            pass


def _doctor_client_matches_settings(
    candidate: object,
    settings: LangSmithEvalSettings,
) -> bool:
    """Verify routing, privacy, transport, and write-blocking SDK invariants."""

    if type(candidate) is not Client:
        return False
    client = candidate
    expected_key = settings.api_key.get_secret_value()
    expected_workspace = (
        str(settings.workspace_id) if settings.workspace_id is not None else None
    )
    try:
        write_routes = client._write_api_urls
        route_key = write_routes.get(settings.api_url)
        retry_config = client.retry_config
        session = client.session
        return (
            client.api_url == settings.api_url
            and client.workspace_id == expected_workspace
            and isinstance(client.api_key, str)
            and hmac.compare_digest(client.api_key, expected_key)
            and len(write_routes) == 1
            and isinstance(route_key, str)
            and hmac.compare_digest(route_key, expected_key)
            and client.tracing_mode == "langsmith"
            and client.tracing_sample_rate == _TASK1_TRACING_SAMPLING_RATE
            and client.tracing_queue is None
            and client._anonymizer is _deny_all_trace_content
            and client._hide_inputs is True
            and client._hide_outputs is True
            and client._hide_metadata is True
            and client._omit_traced_runtime_info is True
            and client._process_buffered_run_ops is None
            and client._pyo3_client is None
            and client._custom_headers == {}
            and client._oauth_access_token is None
            and client._profile_auth is None
            and client._failed_traces_dir is None
            and client.timeout_ms == _CLIENT_TIMEOUT_MS
            and isinstance(retry_config, Retry)
            and retry_config.total == 0
            and retry_config.connect == 0
            and retry_config.read == 0
            and retry_config.redirect == 0
            and retry_config.status == 0
            and retry_config.other == 0
            and type(session) is _Task1ReadOnlySession
            and type(session).request is _TASK1_SESSION_REQUEST
            and type(session).send is _TASK1_SESSION_SEND
            and session.is_sealed_for(client._headers)
        )
    except Exception:
        return False


def build_langsmith_eval_runtime(
    settings: LangSmithEvalSettings,
) -> LangSmithEvalRuntime:
    """Construct a pinned, write-blocked client without posting a trace."""

    validated = validate_langsmith_eval_settings(settings)

    session = _Task1ReadOnlySession()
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
            anonymizer=_deny_all_trace_content,
            hide_inputs=True,
            hide_outputs=True,
            hide_metadata=True,
            omit_traced_runtime_info=True,
            auto_batch_tracing=False,
            tracing_mode="langsmith",
            # Task 1 is read-only. Task 2 must introduce and verify a complete
            # outbound allowlist before this boundary permits one trace upload.
            tracing_sampling_rate=_TASK1_TRACING_SAMPLING_RATE,
        )
        session.seal(client._headers)
    except Exception:
        session.close()
        raise LangSmithEvalConfigurationError("configuration_invalid") from None
    return LangSmithEvalRuntime(
        settings=validated,
        doctor_client=client,
        factory_marker=_RUNTIME_FACTORY_MARKER,
    )


def validate_langsmith_eval_settings(
    settings: LangSmithEvalSettings,
) -> LangSmithEvalSettings:
    """Revalidate destination settings and all ambient routing before I/O."""

    if type(settings) is not LangSmithEvalSettings:
        raise LangSmithEvalConfigurationError("configuration_invalid")
    try:
        validated = LangSmithEvalSettings.model_validate(
            settings.model_dump(mode="python", warnings="none")
        )
    except (AttributeError, TypeError, ValueError, ValidationError):
        raise LangSmithEvalConfigurationError("configuration_invalid") from None

    try:
        ensure_cloud_tracing_disabled()
    except UnsafeRuntimeConfigurationError:
        raise LangSmithEvalConfigurationError("configuration_invalid") from None
    if any(
        os.environ.get(name, "").strip()
        for name in _FORBIDDEN_LANGSMITH_ROUTING_VARIABLES
    ):
        raise LangSmithEvalConfigurationError("configuration_invalid")
    ambient_endpoint = os.environ.get("LANGSMITH_ENDPOINT", "").strip()
    if ambient_endpoint and ambient_endpoint != validated.api_url:
        raise LangSmithEvalConfigurationError("configuration_invalid")
    ambient_workspace = os.environ.get("LANGSMITH_WORKSPACE_ID", "").strip()
    expected_workspace = (
        str(validated.workspace_id) if validated.workspace_id is not None else ""
    )
    if ambient_workspace and ambient_workspace != expected_workspace:
        raise LangSmithEvalConfigurationError("configuration_invalid")
    ambient_key = os.environ.get("LANGSMITH_API_KEY", "").strip()
    if ambient_key and not hmac.compare_digest(
        ambient_key,
        validated.api_key.get_secret_value(),
    ):
        raise LangSmithEvalConfigurationError("configuration_invalid")
    return validated


@contextmanager
def synthetic_evaluation_tracing(
    runtime: LangSmithEvalRuntime,
    *,
    declared_synthetic: bool,
) -> Iterator[None]:
    """Enable one scoped, replica-free, write-blocked synthetic trace context."""

    if type(runtime) is not LangSmithEvalRuntime:
        raise LangSmithEvalConfigurationError("configuration_invalid")
    if declared_synthetic is not True:
        raise LangSmithEvalConfigurationError("configuration_invalid")
    # Preserve the evaluation API's closed error contract. The foundation
    # authorizer independently repeats this code-owned attestation before it
    # grants the capability.
    runtime._authorized_client()
    with _authorize_synthetic_evaluation_tracing(
        runtime=runtime,
        declared_synthetic=declared_synthetic,
    ) as (client, project_name):
        with tracing_context(
            enabled=True,
            client=client,
            project_name=project_name,
            parent=False,
            replicas=[],
        ):
            ensure_cloud_tracing_disabled()
            try:
                yield
            finally:
                ensure_cloud_tracing_disabled()


class LangSmithDoctorResult(BaseModel):
    """Closed, printable result containing no SDK message or account data."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        revalidate_instances="always",
    )

    status: DoctorStatus
    exit_code: Literal[0, 2, 3, 4]
    project_name: Literal["financial-reviewer-week4-evals"] = (
        SYNTHETIC_EVALUATION_LANGSMITH_PROJECT
    )
    endpoint_region: Literal["us"] = "us"
    global_tracing_enabled: Literal[False] = False
    workspace_configured: bool = False


def _doctor_result(
    status: DoctorStatus,
    *,
    workspace_configured: bool = False,
) -> LangSmithDoctorResult:
    """Map a closed status to the stable command exit contract."""

    if status == "ready":
        exit_code: Literal[0, 2, 3, 4] = 0
    elif status in {"configuration_missing", "configuration_invalid"}:
        exit_code = 2
    elif status == "authentication_failed":
        exit_code = 3
    else:
        exit_code = 4
    return LangSmithDoctorResult(
        status=status,
        exit_code=exit_code,
        workspace_configured=workspace_configured,
    )


def run_langsmith_doctor(
    environ: Mapping[str, str] | None = None,
) -> LangSmithDoctorResult:
    """Authenticate with one forced read and normalize every failure safely."""

    try:
        settings = load_langsmith_eval_settings(environ)
    except LangSmithEvalConfigurationError as exc:
        return _doctor_result(exc.code)

    workspace_configured = settings.workspace_id is not None
    suppressed_stdout = io.StringIO()
    suppressed_stderr = io.StringIO()
    runtime: LangSmithEvalRuntime | None = None
    try:
        with warnings.catch_warnings(), redirect_stdout(
            suppressed_stdout
        ), redirect_stderr(suppressed_stderr):
            warnings.simplefilter("ignore")
            runtime = build_langsmith_eval_runtime(settings)
            runtime._doctor_list_one_project()
    except LangSmithAuthError:
        return _doctor_result(
            "authentication_failed",
            workspace_configured=workspace_configured,
        )
    except LangSmithRequestTimeout:
        return _doctor_result(
            "connection_timeout",
            workspace_configured=workspace_configured,
        )
    except LangSmithConnectionError:
        return _doctor_result(
            "connection_failed",
            workspace_configured=workspace_configured,
        )
    except LangSmithRateLimitError:
        return _doctor_result(
            "rate_limited",
            workspace_configured=workspace_configured,
        )
    except LangSmithUserError:
        return _doctor_result(
            "configuration_invalid",
            workspace_configured=workspace_configured,
        )
    except LangSmithError:
        return _doctor_result(
            "service_unavailable",
            workspace_configured=workspace_configured,
        )
    except Exception:
        return _doctor_result(
            "service_unavailable",
            workspace_configured=workspace_configured,
        )
    finally:
        if runtime is not None:
            with warnings.catch_warnings(), redirect_stdout(
                suppressed_stdout
            ), redirect_stderr(suppressed_stderr):
                warnings.simplefilter("ignore")
                runtime.close()
    return _doctor_result("ready", workspace_configured=workspace_configured)


__all__ = [
    "DEFAULT_LANGSMITH_DOTENV_PATH",
    "LANGSMITH_EVALUATION_API_URL",
    "LangSmithDoctorResult",
    "LangSmithEvalConfigurationError",
    "LangSmithEvalRuntime",
    "LangSmithEvalSettings",
    "build_langsmith_eval_runtime",
    "load_langsmith_eval_settings",
    "run_langsmith_doctor",
    "synthetic_evaluation_tracing",
    "validate_langsmith_eval_settings",
]
