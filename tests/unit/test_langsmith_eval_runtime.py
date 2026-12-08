from __future__ import annotations

import asyncio
from uuid import uuid4

from langsmith import Client, trace, tracing_context
from langsmith.run_helpers import get_tracing_context
from langsmith.utils import LangSmithError
from pydantic import SecretStr
import pytest
from requests import Session
from requests.adapters import HTTPAdapter

from financial_reviewer.evals import langsmith_runtime as runtime_module
from financial_reviewer.evals.langsmith_runtime import (
    LANGSMITH_EVALUATION_API_URL,
    LangSmithEvalConfigurationError,
    LangSmithEvalSettings,
    build_langsmith_eval_runtime,
    synthetic_evaluation_tracing,
)
from financial_reviewer.foundation.config import (
    SYNTHETIC_EVALUATION_LANGSMITH_PROJECT,
    LocalModelSettings,
    UnsafeRuntimeConfigurationError,
    _authorize_synthetic_evaluation_tracing,
    ensure_cloud_tracing_disabled,
)


TEST_API_KEY = "lsv2_pt_test-only-not-a-secret"
PRIVACY_SENTINEL = "SYNTHETIC-PRIVATE-VALUE-MUST-NOT-LEAVE"


@pytest.mark.parametrize(
    "environ",
    [
        {},
        {"LANGSMITH_API_KEY": "   "},
    ],
)
def test_eval_settings_require_a_nonempty_api_key(
    environ: dict[str, str],
) -> None:
    with pytest.raises(LangSmithEvalConfigurationError) as captured:
        LangSmithEvalSettings.from_environment(environ)

    assert captured.value.code == "configuration_missing"
    assert TEST_API_KEY not in str(captured.value)


def test_eval_settings_keep_secrets_out_of_repr_and_serialization() -> None:
    settings = LangSmithEvalSettings.from_environment(
        {"LANGSMITH_API_KEY": PRIVACY_SENTINEL}
    )

    rendered = repr(settings) + settings.model_dump_json()
    assert PRIVACY_SENTINEL not in rendered
    assert settings.api_key.get_secret_value() == PRIVACY_SENTINEL


@pytest.mark.parametrize(
    "name",
    [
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
    ],
)
def test_eval_settings_reject_ambient_routing_configuration(name: str) -> None:
    with pytest.raises(LangSmithEvalConfigurationError) as captured:
        LangSmithEvalSettings.from_environment(
            {
                "LANGSMITH_API_KEY": TEST_API_KEY,
                name: "unapproved-value",
            }
        )

    assert captured.value.code == "configuration_invalid"


def test_eval_settings_reject_an_alternate_endpoint_without_echoing_it() -> None:
    unapproved_endpoint = f"https://{PRIVACY_SENTINEL}.invalid"
    with pytest.raises(LangSmithEvalConfigurationError) as captured:
        LangSmithEvalSettings.from_environment(
            {
                "LANGSMITH_API_KEY": TEST_API_KEY,
                "LANGSMITH_ENDPOINT": unapproved_endpoint,
            }
        )

    assert captured.value.code == "configuration_invalid"
    assert unapproved_endpoint not in str(captured.value)


def test_eval_settings_reject_invalid_workspace_without_echoing_it() -> None:
    invalid_workspace = f"workspace-{PRIVACY_SENTINEL}"
    with pytest.raises(LangSmithEvalConfigurationError) as captured:
        LangSmithEvalSettings.from_environment(
            {
                "LANGSMITH_API_KEY": TEST_API_KEY,
                "LANGSMITH_WORKSPACE_ID": invalid_workspace,
            }
        )

    assert captured.value.code == "configuration_invalid"
    assert invalid_workspace not in str(captured.value)


def test_api_key_alone_is_inert_for_the_local_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", TEST_API_KEY)

    ensure_cloud_tracing_disabled()
    settings = LocalModelSettings()

    assert settings.provider == "ollama"


def test_task1_client_is_pinned_masked_and_write_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class CapturingClient:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)
            self._headers = {}

    monkeypatch.setattr(runtime_module, "Client", CapturingClient)
    settings = LangSmithEvalSettings.from_environment(
        {"LANGSMITH_API_KEY": TEST_API_KEY}
    )

    runtime = build_langsmith_eval_runtime(settings)

    assert captured["api_url"] == LANGSMITH_EVALUATION_API_URL
    assert captured["api_key"] == TEST_API_KEY
    assert captured["workspace_id"] == ""
    assert captured["hide_inputs"] is True
    assert captured["hide_outputs"] is True
    assert captured["hide_metadata"] is True
    assert captured["omit_traced_runtime_info"] is True
    assert captured["auto_batch_tracing"] is False
    assert captured["tracing_mode"] == "langsmith"
    assert captured["tracing_sampling_rate"] == 0.0
    assert captured["timeout_ms"] == (5_000, 15_000)
    assert captured["session"].trust_env is False
    assert captured["retry_config"].total == 0
    anonymizer = captured["anonymizer"]
    assert callable(anonymizer)
    assert anonymizer({"document_text": PRIVACY_SENTINEL}) == {}
    assert anonymizer(
        {
            "error": PRIVACY_SENTINEL,
            "prompt": PRIVACY_SENTINEL,
            "metadata": {"employee_name": PRIVACY_SENTINEL},
        }
    ) == {"error": "sanitized_evaluation_error"}
    runtime.close()


def test_client_constructor_failure_is_normalized_without_private_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingClient:
        def __init__(self, **kwargs: object) -> None:
            raise RuntimeError(PRIVACY_SENTINEL)

    monkeypatch.setattr(runtime_module, "Client", FailingClient)
    settings = LangSmithEvalSettings(api_key=TEST_API_KEY)

    with pytest.raises(LangSmithEvalConfigurationError) as captured:
        build_langsmith_eval_runtime(settings)

    assert captured.value.code == "configuration_invalid"
    assert PRIVACY_SENTINEL not in str(captured.value)


def test_constructed_settings_are_revalidated_before_client_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client_calls = 0

    def forbidden_client(**kwargs: object) -> object:
        nonlocal client_calls
        client_calls += 1
        return object()

    monkeypatch.setattr(runtime_module, "Client", forbidden_client)
    unsafe = LangSmithEvalSettings.model_construct(
        api_key=SecretStr(TEST_API_KEY),
        api_url="https://unapproved.invalid",
        project_name=SYNTHETIC_EVALUATION_LANGSMITH_PROJECT,
        workspace_id=None,
    )

    with pytest.raises(LangSmithEvalConfigurationError):
        build_langsmith_eval_runtime(unsafe)

    assert client_calls == 0


def test_authorized_context_is_client_bound_scoped_and_replica_free() -> None:
    settings = LangSmithEvalSettings.from_environment(
        {"LANGSMITH_API_KEY": TEST_API_KEY}
    )
    runtime = build_langsmith_eval_runtime(settings)

    try:
        ensure_cloud_tracing_disabled()
        with synthetic_evaluation_tracing(runtime, declared_synthetic=True):
            ensure_cloud_tracing_disabled()
            context = get_tracing_context()
            assert context["enabled"] is True
            assert context["project_name"] == SYNTHETIC_EVALUATION_LANGSMITH_PROJECT
            assert context["parent"] is None
            assert context["distributed_parent_id"] is None
            assert context["replicas"] == []
            assert context["tags"] is None
            assert context["metadata"] is None
        ensure_cloud_tracing_disabled()
        assert get_tracing_context()["enabled"] is None
    finally:
        runtime.close()


def test_safe_root_trace_is_accepted_but_task1_emits_no_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    egress_calls: list[str] = []

    def capture_create(*args: object, **kwargs: object) -> None:
        egress_calls.append("create")

    def capture_update(*args: object, **kwargs: object) -> None:
        egress_calls.append("update")

    monkeypatch.setattr(Client, "_create_run", capture_create)
    monkeypatch.setattr(Client, "_update_run", capture_update)
    settings = LangSmithEvalSettings.from_environment(
        {"LANGSMITH_API_KEY": TEST_API_KEY}
    )
    runtime = build_langsmith_eval_runtime(settings)

    try:
        with synthetic_evaluation_tracing(runtime, declared_synthetic=True):
            with trace(
                PRIVACY_SENTINEL,
                inputs={"document_text": PRIVACY_SENTINEL},
            ) as run:
                ensure_cloud_tracing_disabled()
                run.add_event({"name": PRIVACY_SENTINEL})
                run.end(outputs={"raw_model_output": PRIVACY_SENTINEL})
    finally:
        runtime.close()

    assert egress_calls == []


def test_read_only_transport_rejects_orphan_updates_and_resource_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter_dispatches = 0

    def forbidden_dispatch(*args: object, **kwargs: object):
        nonlocal adapter_dispatches
        adapter_dispatches += 1
        raise AssertionError("no Task 1 write may reach an adapter")

    monkeypatch.setattr(Session, "send", forbidden_dispatch)
    settings = LangSmithEvalSettings(api_key=TEST_API_KEY)
    runtime = build_langsmith_eval_runtime(settings)
    client = runtime._LangSmithEvalRuntime__doctor_client

    try:
        with pytest.raises(LangSmithError):
            client.create_run(
                name=PRIVACY_SENTINEL,
                inputs={"document_text": PRIVACY_SENTINEL},
                run_type="chain",
                id=uuid4(),
                trace_id=uuid4(),
                project_name=SYNTHETIC_EVALUATION_LANGSMITH_PROJECT,
            )
        with pytest.raises(LangSmithError):
            client.update_run(
                uuid4(),
                trace_id=uuid4(),
                outputs={"raw_model_output": PRIVACY_SENTINEL},
            )
        with pytest.raises(LangSmithError):
            client.update_run(
                uuid4(),
                trace_id=uuid4(),
                api_url="https://unapproved.invalid",
            )
        with pytest.raises(LangSmithError):
            client.create_dataset(
                dataset_name=PRIVACY_SENTINEL,
                metadata={"document_text": PRIVACY_SENTINEL},
            )
    finally:
        runtime.close()

    assert adapter_dispatches == 0


def test_build_rejects_legacy_workspace_environment_even_with_valid_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = LangSmithEvalSettings(api_key=TEST_API_KEY)
    monkeypatch.setenv(
        "LANGCHAIN_WORKSPACE_ID",
        "11111111-1111-1111-1111-111111111111",
    )
    with pytest.raises(LangSmithEvalConfigurationError):
        build_langsmith_eval_runtime(settings)


def test_trace_scope_exposes_only_an_immutable_no_network_sink() -> None:
    settings = LangSmithEvalSettings(api_key=TEST_API_KEY)
    runtime = build_langsmith_eval_runtime(settings)

    try:
        with synthetic_evaluation_tracing(runtime, declared_synthetic=True):
            trace_sink = get_tracing_context()["client"]
            assert not isinstance(trace_sink, Client)
            for forbidden_name in (
                "api_key",
                "api_url",
                "session",
                "workspace_id",
                "_get_langsmith_api_sync",
                "create_dataset",
            ):
                assert not hasattr(trace_sink, forbidden_name)
            with pytest.raises(AttributeError):
                trace_sink.session = Session()
            trace_sink.create_run(
                name=PRIVACY_SENTINEL,
                inputs={"document_text": PRIVACY_SENTINEL},
                run_type="chain",
            )
            trace_sink.update_run(
                uuid4(),
                outputs={"raw_model_output": PRIVACY_SENTINEL},
            )
    finally:
        runtime.close()


def test_runtime_cannot_be_constructed_with_a_foreign_factory_marker() -> None:
    settings = LangSmithEvalSettings(api_key=TEST_API_KEY)

    with pytest.raises(LangSmithEvalConfigurationError):
        runtime_module.LangSmithEvalRuntime(
            settings=settings,
            doctor_client=object(),
            factory_marker=object(),
        )


def test_foundation_authorizer_rejects_a_foreign_runtime() -> None:
    with pytest.raises(UnsafeRuntimeConfigurationError):
        with _authorize_synthetic_evaluation_tracing(
            runtime=object(),
            declared_synthetic=True,
        ):
            pass


@pytest.mark.parametrize(
    "mutation",
    [
        "session_header",
        "session_params",
        "session_adapter",
        "session_replacement",
        "client_header",
        "anonymizer",
        "api_key",
        "write_route",
        "retry_policy",
    ],
)
def test_transport_or_auth_mutation_blocks_the_doctor_read(mutation: str) -> None:
    settings = LangSmithEvalSettings(api_key=TEST_API_KEY)
    runtime = build_langsmith_eval_runtime(settings)
    client = runtime._LangSmithEvalRuntime__doctor_client

    if mutation == "session_header":
        client.session.headers["X-Private"] = PRIVACY_SENTINEL
    elif mutation == "session_params":
        client.session.params["private"] = PRIVACY_SENTINEL
    elif mutation == "session_adapter":
        client.session.mount(
            "https://api.smith.langchain.com",
            HTTPAdapter(),
        )
    elif mutation == "session_replacement":
        client.session = Session()
    elif mutation == "client_header":
        client._headers["X-Private"] = PRIVACY_SENTINEL
    elif mutation == "anonymizer":
        client._anonymizer = lambda value: value
    elif mutation == "api_key":
        client.api_key = PRIVACY_SENTINEL
    elif mutation == "write_route":
        client._write_api_urls = {"https://unapproved.invalid": PRIVACY_SENTINEL}
    elif mutation == "retry_policy":
        client.retry_config = HTTPAdapter().max_retries

    try:
        with pytest.raises(LangSmithEvalConfigurationError):
            runtime._doctor_list_one_project()
    finally:
        runtime.close()


def test_inherited_async_permit_is_revoked_after_parent_scope_exits() -> None:
    async def exercise(runtime) -> bool:
        child_started = asyncio.Event()
        release_child = asyncio.Event()

        async def inherited_child() -> bool:
            child_started.set()
            await release_child.wait()
            try:
                ensure_cloud_tracing_disabled()
            except UnsafeRuntimeConfigurationError:
                return True
            return False

        with synthetic_evaluation_tracing(runtime, declared_synthetic=True):
            child = asyncio.create_task(inherited_child())
            await child_started.wait()
        release_child.set()
        return await child

    settings = LangSmithEvalSettings(api_key=TEST_API_KEY)
    runtime = build_langsmith_eval_runtime(settings)
    try:
        assert asyncio.run(exercise(runtime)) is True
    finally:
        runtime.close()


def test_raw_or_foreign_langsmith_context_still_fails_closed() -> None:
    foreign_client = Client(
        api_url=LANGSMITH_EVALUATION_API_URL,
        api_key=TEST_API_KEY,
        info={},
        auto_batch_tracing=False,
    )
    with tracing_context(
        enabled=True,
        client=foreign_client,
        project_name=SYNTHETIC_EVALUATION_LANGSMITH_PROJECT,
        parent=False,
        replicas=[],
    ):
        with pytest.raises(UnsafeRuntimeConfigurationError):
            ensure_cloud_tracing_disabled()
    foreign_client.close(timeout=0)


def test_eval_context_rejects_non_synthetic_and_nested_use() -> None:
    settings = LangSmithEvalSettings.from_environment(
        {"LANGSMITH_API_KEY": TEST_API_KEY}
    )
    runtime = build_langsmith_eval_runtime(settings)

    try:
        with pytest.raises(LangSmithEvalConfigurationError):
            with synthetic_evaluation_tracing(runtime, declared_synthetic=False):
                pass

        with synthetic_evaluation_tracing(runtime, declared_synthetic=True):
            with pytest.raises(UnsafeRuntimeConfigurationError):
                with synthetic_evaluation_tracing(runtime, declared_synthetic=True):
                    pass
    finally:
        runtime.close()


def test_eval_context_always_resets_after_an_exception() -> None:
    settings = LangSmithEvalSettings.from_environment(
        {"LANGSMITH_API_KEY": TEST_API_KEY}
    )
    runtime = build_langsmith_eval_runtime(settings)

    try:
        with pytest.raises(RuntimeError, match="controlled test failure"):
            with synthetic_evaluation_tracing(runtime, declared_synthetic=True):
                raise RuntimeError("controlled test failure")

        ensure_cloud_tracing_disabled()
        assert get_tracing_context()["enabled"] is None
    finally:
        runtime.close()


def test_ambient_tracing_is_forbidden_even_with_eval_credentials() -> None:
    with pytest.raises(LangSmithEvalConfigurationError) as captured:
        LangSmithEvalSettings.from_environment(
            {
                "LANGSMITH_API_KEY": TEST_API_KEY,
                "LANGSMITH_TRACING": "true",
            }
        )

    assert captured.value.code == "configuration_invalid"
