import pytest
from pydantic import ValidationError

from financial_reviewer.foundation.config import (
    BedrockSettings,
    LocalModelSettings,
    UnsafeRuntimeConfigurationError,
    load_inference_settings,
)

OLLAMA = {"FINANCIAL_REVIEWER_MODEL_PROVIDER": "ollama"}
BEDROCK = {
    "FINANCIAL_REVIEWER_MODEL_PROVIDER": "bedrock",
    "FINANCIAL_REVIEWER_BEDROCK_MODEL_ID": "us.anthropic.claude-haiku-5-5",
    "FINANCIAL_REVIEWER_BEDROCK_ALLOWED_MODEL_IDS": "us.anthropic.claude-haiku-5-5",
}


def _with(base: dict[str, str], **extra: str) -> dict[str, str]:
    return {**base, **extra}


def test_missing_provider_fails_closed():
    with pytest.raises(UnsafeRuntimeConfigurationError, match="must be selected"):
        load_inference_settings({})


def test_unknown_provider_fails_closed():
    with pytest.raises(UnsafeRuntimeConfigurationError, match="unknown"):
        load_inference_settings({"FINANCIAL_REVIEWER_MODEL_PROVIDER": "azure"})


@pytest.mark.parametrize("value", ["false", "true"])
def test_removed_cloud_fallback_setting_fails_for_any_value(value):
    environ = _with(OLLAMA, FINANCIAL_REVIEWER_ALLOW_CLOUD_FALLBACK=value)

    with pytest.raises(UnsafeRuntimeConfigurationError, match="was removed"):
        load_inference_settings(environ)


def test_ollama_provider_returns_ollama_settings():
    settings = load_inference_settings(OLLAMA)

    assert isinstance(settings, LocalModelSettings)
    assert settings.provider == "ollama"


def test_ollama_rejects_non_loopback_base_url():
    environ = _with(OLLAMA, FINANCIAL_REVIEWER_OLLAMA_BASE_URL="https://example.invalid:11434")

    with pytest.raises(UnsafeRuntimeConfigurationError, match="Ollama settings failed"):
        load_inference_settings(environ)


def test_ollama_rejects_bedrock_settings():
    environ = _with(OLLAMA, FINANCIAL_REVIEWER_BEDROCK_MODEL_ID="us.anthropic.claude-haiku-5-5")

    with pytest.raises(UnsafeRuntimeConfigurationError, match="not allowed with the ollama"):
        load_inference_settings(environ)


def test_bedrock_provider_returns_bedrock_settings():
    settings = load_inference_settings(BEDROCK)

    assert isinstance(settings, BedrockSettings)
    assert settings.region == "us-east-1"
    assert settings.model_id == "us.anthropic.claude-haiku-5-5"


def test_bedrock_without_model_id_fails():
    environ = {
        "FINANCIAL_REVIEWER_MODEL_PROVIDER": "bedrock",
        "FINANCIAL_REVIEWER_BEDROCK_ALLOWED_MODEL_IDS": "us.anthropic.claude-haiku-5-5",
    }

    with pytest.raises(UnsafeRuntimeConfigurationError, match="failed validation"):
        load_inference_settings(environ)


def test_bedrock_without_allowlist_fails():
    environ = {
        "FINANCIAL_REVIEWER_MODEL_PROVIDER": "bedrock",
        "FINANCIAL_REVIEWER_BEDROCK_MODEL_ID": "us.anthropic.claude-haiku-5-5",
    }

    with pytest.raises(UnsafeRuntimeConfigurationError, match="failed validation"):
        load_inference_settings(environ)


def test_bedrock_global_profile_fails_without_echoing_the_value():
    environ = _with(
        BEDROCK,
        FINANCIAL_REVIEWER_BEDROCK_MODEL_ID="global.secret-marker-7f3a",
        FINANCIAL_REVIEWER_BEDROCK_ALLOWED_MODEL_IDS="global.secret-marker-7f3a",
    )

    with pytest.raises(UnsafeRuntimeConfigurationError) as raised:
        load_inference_settings(environ)
    assert "secret-marker" not in str(raised.value)


def test_bedrock_model_outside_allowlist_fails():
    environ = _with(
        BEDROCK,
        FINANCIAL_REVIEWER_BEDROCK_ALLOWED_MODEL_IDS="us.anthropic.claude-sonnet-5-5",
    )

    with pytest.raises(UnsafeRuntimeConfigurationError, match="failed validation"):
        load_inference_settings(environ)


def test_bedrock_region_setting_is_unknown_because_region_is_fixed():
    environ = _with(BEDROCK, FINANCIAL_REVIEWER_BEDROCK_REGION="us-west-2")

    with pytest.raises(UnsafeRuntimeConfigurationError, match="unknown Bedrock setting"):
        load_inference_settings(environ)


def test_bedrock_rejects_ollama_settings():
    environ = _with(BEDROCK, FINANCIAL_REVIEWER_OLLAMA_MODEL="qwen2.5:3b")

    with pytest.raises(UnsafeRuntimeConfigurationError, match="not allowed with the bedrock"):
        load_inference_settings(environ)


@pytest.mark.parametrize("value", ["0", "5000", "many"])
def test_bedrock_output_token_limit_is_bounded(value):
    environ = _with(BEDROCK, FINANCIAL_REVIEWER_BEDROCK_MAX_OUTPUT_TOKENS=value)

    with pytest.raises(UnsafeRuntimeConfigurationError, match="failed validation"):
        load_inference_settings(environ)


def test_bedrock_settings_reject_any_region_other_than_us_east_1():
    with pytest.raises(ValidationError):
        BedrockSettings(
            region="eu-west-1",
            model_id="us.anthropic.claude-haiku-5-5",
            allowed_model_ids=("us.anthropic.claude-haiku-5-5",),
        )
