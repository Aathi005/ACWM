"""Phase-1 mock LLM provider contract tests.

`LLM_PROVIDER=mock`. `get_llm_provider(get_settings())` -> `MockProvider`.
`name=="mock"`, `is_available() is True`, deterministic `Answer`,
`is_mock=True`, `provider="mock"`, `answer` str, `sources==[]`. No network /
no paid APIs. No openai/google/local. Strict Python 3.9.6; no `X | Y`.
"""
from __future__ import annotations

import os

from app.acwm.schemas import Answer
from app.generation.llm_interface import LLMProvider, get_llm_provider
from app.generation.providers.mock import MockProvider
from app.utils.config import get_settings


def test_llm_provider_contract_importable():
    assert LLMProvider is not None
    assert callable(get_llm_provider)


def test_llm_provider_mock_environment():
    os.environ["LLM_PROVIDER"] = "mock"
    get_settings.cache_clear()
    assert get_settings().llm_provider == "mock"


def test_get_llm_provider_returns_mock_provider():
    os.environ["LLM_PROVIDER"] = "mock"
    get_settings.cache_clear()
    provider = get_llm_provider(get_settings())
    assert isinstance(provider, MockProvider)
    assert provider.name == "mock"
    assert provider.is_available() is True


def test_mock_provider_generate_returns_deterministic_answer():
    provider = get_llm_provider(get_settings())
    assert isinstance(provider, MockProvider)

    kwargs = dict(
        prompt="Assembled prompt context. Question?",
        query="What is ACWM?",
        context="Some evidence context.",
        max_tokens=128,
        temperature=0.0,
    )
    first = provider.generate(**kwargs)
    second = provider.generate(**kwargs)

    assert isinstance(first, Answer)
    assert isinstance(second, Answer)
    assert first.is_mock is True
    assert first.provider == "mock"
    assert isinstance(first.answer, str)
    assert first.answer  # non-empty string
    assert first.sources == []
    # deterministic: two calls equal answer
    assert first.answer == second.answer
    assert first == second


def test_mock_provider_is_available_true():
    provider = MockProvider()
    assert provider.is_available() is True
    assert provider.name == "mock"


def test_backend_main_get_llm_provider_returns_mock():
    import app.backend.main as backend_main

    backend_main._state.clear()
    get_settings.cache_clear()
    os.environ["LLM_PROVIDER"] = "mock"

    cfg = backend_main._get_config()
    provider = backend_main.get_llm_provider(cfg)
    assert isinstance(provider, MockProvider)
    assert provider.name == "mock"
    assert provider.is_available() is True
    backend_main._state.clear()
