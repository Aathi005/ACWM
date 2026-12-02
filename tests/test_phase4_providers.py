"""Phase 4 — pluggable LLM provider tests (fully offline).

Every real provider is exercised through an injected duck-typed HTTP client
(``post(url, json=..., headers=..., timeout=...)`` returning an object with
``status_code`` / ``text`` / ``json()``). Transport failures are simulated by
monkeypatching ``make_client`` inside the provider module, so no socket is
ever opened and no credential is required.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from app.acwm.schemas import Answer
from app.generation.llm_interface import (
    ProviderConfigurationError,
    ProviderRequestError,
    get_llm_provider,
)
from app.generation.providers.base import LLMProviderError
from app.generation.providers.google import GoogleProvider
from app.generation.providers.local import LocalProvider
from app.generation.providers.mock import MockProvider
from app.generation.providers.openai import OpenAIProvider

pytestmark = pytest.mark.usefixtures("repo_data_guard")

_MODULES = {
    "openai": "app.generation.providers.openai",
    "google": "app.generation.providers.google",
    "local": "app.generation.providers.local",
}
_CLASSES = {
    "openai": OpenAIProvider,
    "google": GoogleProvider,
    "local": LocalProvider,
}


# ── Test doubles ────────────────────────────────────────────────────
class FakeResponse:
    """Minimal stand-in for ``httpx.Response``."""

    def __init__(self, status_code=200, payload=None, text="", json_error=False):
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error
        self.text = text

    def json(self):
        if self._json_error:
            raise ValueError("response body is not valid JSON")
        return self._payload


class FakeClient:
    """Records ``post`` calls; never touches the network."""

    def __init__(self, response=None, exc=None):
        self.response = response
        self.exc = exc
        self.calls = []
        self.closed = False

    def post(self, url, json=None, headers=None, timeout=None):  # noqa: A002 - httpx kwarg
        self.calls.append(
            {"url": url, "json": json, "headers": headers, "timeout": timeout}
        )
        if self.exc is not None:
            raise self.exc
        return self.response

    def close(self):
        self.closed = True


def _explode(settings):
    raise AssertionError("no HTTP client may be created here")


def _make_settings(**overrides):
    values = {
        "openai_api_key": "",
        "openai_model": "gpt-4o-mini",
        "openai_base_url": "https://api.openai.com/v1",
        "google_api_key": "",
        "google_model": "gemini-1.5-flash",
        "google_base_url": "https://generativelanguage.googleapis.com/v1beta",
        "local_llm_url": "http://localhost:11434",
        "local_llm_model": "llama3",
        "request_timeout_seconds": 5.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


# ── Factory dispatch ────────────────────────────────────────────────
@pytest.mark.parametrize("name", ["mock", "openai", "google", "local"])
def test_factory_dispatches_every_supported_provider(name):
    provider = get_llm_provider(SimpleNamespace(llm_provider=name))

    assert provider.name == name
    if name == "mock":
        assert isinstance(provider, MockProvider)
    else:
        assert isinstance(provider, _CLASSES[name])


def test_factory_unknown_provider_raises_value_error():
    with pytest.raises(ValueError) as excinfo:
        get_llm_provider(SimpleNamespace(llm_provider="definitely-not-a-provider"))
    assert "definitely-not-a-provider" in str(excinfo.value)


def test_factory_none_settings_defaults_to_mock():
    provider = get_llm_provider(None)
    assert isinstance(provider, MockProvider)
    assert provider.name == "mock"


def test_mock_provider_is_deterministic_and_offline():
    provider = get_llm_provider(SimpleNamespace(llm_provider="mock"))
    assert provider.is_available() is True

    answer = provider.generate(prompt="ignored prompt", query="What is ACWM?")
    assert isinstance(answer, Answer)
    assert answer.is_mock is True
    assert answer.provider == "mock"
    assert answer.model == "mock"
    assert answer.sources == []
    assert "What is ACWM?" in answer.answer
    assert provider.generate(prompt="x").answer == "Mock LLM response for prompt: x"


# ── Happy paths with injected clients ───────────────────────────────
def test_openai_happy_path_request_and_answer():
    settings = _make_settings(
        openai_api_key="sk-test-openai-123",
        openai_base_url="https://api.openai.example/v1",
        request_timeout_seconds=7.5,
    )
    response = FakeResponse(
        payload={
            "choices": [{"message": {"role": "assistant", "content": "QASPER was used."}}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 7},
        }
    )
    client = FakeClient(response=response)
    provider = OpenAIProvider(settings=settings, client=client)

    answer = provider.generate(
        prompt="Answer the question", max_tokens=128, temperature=0.2
    )

    assert isinstance(answer, Answer)
    assert answer.answer == "QASPER was used."
    assert answer.is_mock is False
    assert answer.provider == "openai"
    assert answer.model == "gpt-4o-mini"
    assert answer.sources == []
    assert answer.prompt_tokens == 42
    assert answer.completion_tokens == 7

    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["url"] == "https://api.openai.example/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-test-openai-123"
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["timeout"] == 7.5
    assert call["json"]["model"] == "gpt-4o-mini"
    assert call["json"]["messages"] == [{"role": "user", "content": "Answer the question"}]
    assert call["json"]["max_tokens"] == 128
    assert call["json"]["temperature"] == 0.2
    # An injected client is caller-owned: it must never be closed by us.
    assert client.closed is False


def test_google_happy_path_url_and_answer():
    settings = _make_settings(
        google_api_key="google-test-key-abc",
        google_base_url="https://google.example/v1beta",
    )
    response = FakeResponse(
        payload={
            "candidates": [{"content": {"parts": [{"text": "Gemini says hi."}]}}],
            "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 5},
        }
    )
    client = FakeClient(response=response)
    provider = GoogleProvider(settings=settings, client=client)

    answer = provider.generate(prompt="Hello Gemini", max_tokens=64, temperature=0.1)

    assert answer.answer == "Gemini says hi."
    assert answer.is_mock is False
    assert answer.provider == "google"
    assert answer.model == "gemini-1.5-flash"
    assert answer.prompt_tokens == 11
    assert answer.completion_tokens == 5

    call = client.calls[0]
    assert call["url"] == (
        "https://google.example/v1beta/models/gemini-1.5-flash:generateContent"
    )
    assert call["headers"]["x-goog-api-key"] == "google-test-key-abc"
    assert "google-test-key-abc" not in call["url"]
    assert call["json"]["contents"] == [{"parts": [{"text": "Hello Gemini"}]}]
    assert call["json"]["generationConfig"]["temperature"] == 0.1
    assert call["json"]["generationConfig"]["maxOutputTokens"] == 64
    assert client.closed is False


def test_local_native_payload_happy_path():
    settings = _make_settings(local_llm_model="llama3.1")
    response = FakeResponse(
        payload={"response": "Local answer.", "prompt_eval_count": 9, "eval_count": 3}
    )
    client = FakeClient(response=response)
    provider = LocalProvider(settings=settings, client=client)

    answer = provider.generate(
        prompt="Explain MMR", max_tokens=32, temperature=0.0
    )

    assert answer.answer == "Local answer."
    assert answer.is_mock is False
    assert answer.provider == "local"
    assert answer.model == "llama3.1"
    assert answer.prompt_tokens == 9
    assert answer.completion_tokens == 3

    call = client.calls[0]
    assert call["url"] == "http://localhost:11434/api/generate"
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["json"]["model"] == "llama3.1"
    assert call["json"]["prompt"] == "Explain MMR"
    assert call["json"]["stream"] is False
    assert call["json"]["options"]["num_predict"] == 32
    assert call["json"]["options"]["temperature"] == 0.0


def test_local_accepts_openai_compatible_payload():
    settings = _make_settings()
    response = FakeResponse(
        payload={"choices": [{"message": {"content": "compatible answer"}}]}
    )
    client = FakeClient(response=response)
    provider = LocalProvider(settings=settings, client=client)

    answer = provider.generate(prompt="hello")

    assert answer.answer == "compatible answer"
    assert answer.is_mock is False
    assert answer.prompt_tokens is None
    assert answer.completion_tokens is None


# ── is_available: pure credential check, no network ─────────────────
@pytest.mark.parametrize(
    "name,settings,expected",
    [
        ("openai", {"openai_api_key": "sk-test"}, True),
        ("openai", {"openai_api_key": ""}, False),
        ("openai", {}, False),
        ("google", {"google_api_key": "google-test"}, True),
        ("google", {"google_api_key": "   "}, False),
        ("google", {}, False),
        ("local", {"local_llm_url": "http://127.0.0.1:11434"}, True),
        ("local", {"local_llm_url": "   "}, False),
        ("local", {"local_llm_url": None}, False),
    ],
)
def test_is_available_is_offline_credential_check(monkeypatch, name, settings, expected):
    module = importlib.import_module(_MODULES[name])
    monkeypatch.setattr(module, "make_client", _explode)

    provider = _CLASSES[name](settings=_make_settings(**settings))
    assert provider.is_available() is expected


def test_mock_provider_availability_needs_no_configuration():
    assert MockProvider(settings=None).is_available() is True


# ── Configuration errors ────────────────────────────────────────────
@pytest.mark.parametrize(
    "name,expected_setting",
    [
        ("openai", "OPENAI_API_KEY"),
        ("google", "GOOGLE_API_KEY"),
        ("local", "LOCAL_LLM_URL"),
    ],
)
def test_generate_without_configuration_names_the_setting(monkeypatch, name, expected_setting):
    module = importlib.import_module(_MODULES[name])
    monkeypatch.setattr(module, "make_client", _explode)

    provider = _CLASSES[name](settings=_make_settings(openai_api_key="", google_api_key="", local_llm_url=""))
    with pytest.raises(ProviderConfigurationError) as excinfo:
        provider.generate(prompt="hello")

    message = str(excinfo.value)
    assert expected_setting in message
    assert "Configure it or use LLM_PROVIDER=mock" in message
    assert "sk-" not in message


# ── Response failures ───────────────────────────────────────────────
def test_openai_non_2xx_raises_with_status_and_redacted_secret():
    secret = "sk-test-openai-secret-value"
    settings = _make_settings(openai_api_key=secret)
    body = '{"error": "invalid api key ' + secret + '"}' + ("x" * 1000)
    client = FakeClient(response=FakeResponse(status_code=401, text=body))
    provider = OpenAIProvider(settings=settings, client=client)

    with pytest.raises(ProviderRequestError) as excinfo:
        provider.generate(prompt="hello")

    message = str(excinfo.value)
    assert "401" in message
    assert "[REDACTED]" in message
    assert secret not in message
    assert len(message) < 400


def test_google_non_2xx_never_leaks_the_api_key():
    secret = "google-test-secret-key"
    settings = _make_settings(google_api_key=secret)
    client = FakeClient(
        response=FakeResponse(status_code=403, text="forbidden for key " + secret)
    )
    provider = GoogleProvider(settings=settings, client=client)

    with pytest.raises(ProviderRequestError) as excinfo:
        provider.generate(prompt="hello")

    message = str(excinfo.value)
    assert "403" in message
    assert "[REDACTED]" in message
    assert secret not in message
    assert secret not in client.calls[0]["url"]
    assert len(message) < 400


def test_local_non_2xx_raises_provider_request_error():
    settings = _make_settings()
    client = FakeClient(
        response=FakeResponse(status_code=503, text="ollama is not running")
    )
    provider = LocalProvider(settings=settings, client=client)

    with pytest.raises(ProviderRequestError) as excinfo:
        provider.generate(prompt="hello")

    message = str(excinfo.value)
    assert "503" in message
    assert "ollama is not running" in message


@pytest.mark.parametrize(
    "name,payload",
    [
        ("openai", {"choices": []}),
        ("google", {"candidates": []}),
        ("local", {"response": "   "}),
    ],
)
def test_empty_provider_answer_raises_provider_request_error(name, payload):
    provider = _CLASSES[name](
        settings=_make_settings(
            openai_api_key="sk-test",
            google_api_key="google-test",
            local_llm_url="http://127.0.0.1:11434",
        ),
        client=FakeClient(response=FakeResponse(payload=payload)),
    )

    with pytest.raises(ProviderRequestError) as excinfo:
        provider.generate(prompt="hello")

    assert "empty answer" in str(excinfo.value)


@pytest.mark.parametrize("name", ["openai", "google", "local"])
def test_unparsable_response_body_raises_provider_request_error(name):
    provider = _CLASSES[name](
        settings=_make_settings(
            openai_api_key="sk-test",
            google_api_key="google-test",
            local_llm_url="http://127.0.0.1:11434",
        ),
        client=FakeClient(
            response=FakeResponse(status_code=200, text="<html>oops</html>", json_error=True)
        ),
    )

    with pytest.raises(ProviderRequestError) as excinfo:
        provider.generate(prompt="hello")

    assert "unparsable" in str(excinfo.value)


@pytest.mark.parametrize("name", ["openai", "google", "local"])
def test_transport_failure_raises_provider_request_error(monkeypatch, name):
    module = importlib.import_module(_MODULES[name])
    failing_client = FakeClient(exc=ConnectionResetError("connection reset by peer"))
    monkeypatch.setattr(module, "make_client", lambda settings: (failing_client, True))

    provider = _CLASSES[name](
        settings=_make_settings(
            openai_api_key="sk-test",
            google_api_key="google-test",
            local_llm_url="http://127.0.0.1:11434",
        )
    )

    with pytest.raises(ProviderRequestError) as excinfo:
        provider.generate(prompt="hello")

    message = str(excinfo.value)
    assert "ConnectionResetError" in message
    assert "sk-test" not in message
    assert "google-test" not in message
    # The adapter created (and therefore owns) this client.
    assert failing_client.closed is True


def test_provider_error_hierarchy():
    assert issubclass(ProviderConfigurationError, LLMProviderError)
    assert issubclass(ProviderRequestError, LLMProviderError)
    assert issubclass(LLMProviderError, RuntimeError)
