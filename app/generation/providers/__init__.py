"""Pluggable LLM provider adapters for ACWM.

The deterministic :class:`MockProvider` is offline and always available; the
``openai``, ``google`` and ``local`` adapters speak HTTP via ``httpx`` and
therefore do not require the vendor SDKs.
"""

from app.generation.providers.base import (
    LLMProviderError,
    ProviderConfigurationError,
    ProviderRequestError,
)
from app.generation.providers.google import GoogleProvider
from app.generation.providers.local import LocalProvider
from app.generation.providers.mock import MockProvider
from app.generation.providers.openai import OpenAIProvider

__all__ = [
    "MockProvider",
    "OpenAIProvider",
    "GoogleProvider",
    "LocalProvider",
    "LLMProviderError",
    "ProviderConfigurationError",
    "ProviderRequestError",
]
