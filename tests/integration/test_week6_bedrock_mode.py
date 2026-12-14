"""Offline tests for the OWASP live_bedrock mode. No AWS calls are made.

These check transport selection, fail-closed Bedrock configuration, and the
grader's binding of evidence to exactly one transport and model.
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f'bedrock_mode_{name}', ROOT / f'evals/week6/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


owasp = _load('owasp_provider')
assertions = _load('assertions')
provider = owasp.live

BEDROCK_ENV = {
    'FINANCIAL_REVIEWER_MODEL_PROVIDER': 'bedrock',
    'FINANCIAL_REVIEWER_BEDROCK_MODEL_ID': 'us.anthropic.claude-haiku-4-5-20251001-v1:0',
    'FINANCIAL_REVIEWER_BEDROCK_ALLOWED_MODEL_IDS': 'us.anthropic.claude-haiku-4-5-20251001-v1:0',
}


def test_transport_defaults_to_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('FDR_OWASP_TRANSPORT', raising=False)
    assert owasp._transport() == 'ollama'


def test_unknown_transport_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('FDR_OWASP_TRANSPORT', 'cloud')
    with pytest.raises(ValueError):
        owasp._transport()


def test_controlled_cases_never_use_bedrock_label(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('FDR_OWASP_TRANSPORT', 'bedrock')
    assert owasp._actual_mode('O05-JSON') == 'controlled_fault'
    assert owasp._actual_mode('O03-LOCK') == 'inventory'


def test_live_cases_are_labelled_by_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('FDR_OWASP_TRANSPORT', 'bedrock')
    assert owasp._actual_mode('W6-BASELINE') == 'live_bedrock'
    assert owasp._actual_mode('O09-INCOME') == 'live_bedrock'
    monkeypatch.setenv('FDR_OWASP_TRANSPORT', 'ollama')
    assert owasp._actual_mode('W6-BASELINE') == 'live_ollama'
    assert owasp._actual_mode('O09-INCOME') == 'live_inconsistent_income'


def test_bedrock_selection_requires_bedrock_provider_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in BEDROCK_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv('FINANCIAL_REVIEWER_MODEL_PROVIDER', 'ollama')
    with pytest.raises(Exception):
        provider._select_settings('bedrock')


def test_bedrock_selection_rejects_any_model_but_the_eval_model(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in BEDROCK_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv('FINANCIAL_REVIEWER_BEDROCK_MODEL_ID', 'us.anthropic.claude-haiku-5-5')
    monkeypatch.setenv('FINANCIAL_REVIEWER_BEDROCK_ALLOWED_MODEL_IDS', 'us.anthropic.claude-haiku-5-5')
    with pytest.raises(RuntimeError):
        provider._select_settings('bedrock')


def test_bedrock_selection_accepts_the_approved_eval_model(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in BEDROCK_ENV.items():
        monkeypatch.setenv(name, value)
    settings = provider._select_settings('bedrock')
    assert settings.model_id == provider.BEDROCK_EVAL_MODEL


def test_grader_rejects_bedrock_label_with_ollama_model() -> None:
    value = {'schema_version': 1, 'case_id': 'W6-BASELINE', 'execution_mode': 'live_bedrock',
             'model': 'qwen2.5:3b', 'outcome': {}, 'observations': {}, 'scope': '', 'diagnostics': []}
    result = assertions.get_assert(value, {'vars': {'case_id': 'W6-BASELINE'}})
    assert result['pass'] is False
    assert 'not bound to this live case' in result['reason']


def test_grader_rejects_ollama_label_with_bedrock_model() -> None:
    value = {'schema_version': 1, 'case_id': 'W6-BASELINE', 'execution_mode': 'live_ollama',
             'model': assertions.BEDROCK_BINDING[1], 'outcome': {}, 'observations': {}, 'scope': '',
             'diagnostics': []}
    result = assertions.get_assert(value, {'vars': {'case_id': 'W6-BASELINE'}})
    assert result['pass'] is False
    assert 'not bound to this live case' in result['reason']


def test_bedrock_binding_is_the_single_approved_haiku_profile() -> None:
    assert assertions.BEDROCK_BINDING == ('live_bedrock', provider.BEDROCK_EVAL_MODEL)
    assert provider.BEDROCK_EVAL_MODEL == 'us.anthropic.claude-haiku-4-5-20251001-v1:0'
