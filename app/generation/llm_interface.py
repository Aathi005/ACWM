"""Pluggable LLM provider contract and factory for ACWM.

All four providers are implemented: ``mock`` (deterministic, offline),
``openai``, ``google`` and ``local``.  The real providers speak HTTP via
``httpx`` (imported lazily inside each adapter), so the vendor SDKs
(``openai``, ``google-generativeai``) are optional dependencies.

Provider failures raise :class:`LLMProviderError` subclasses
(:class:`ProviderConfigurationError` for missing configuration,
:class:`ProviderRequestError` for transport/response failures).

Python 3.9.6 compatible: ``Optional``/``Union``/``List``/``Dict``/``Any``/
``Literal`` from ``typing``; no PEP 604 union syntax; no built-in generic
subscripting.
"""

from typing import Any, Literal, Optional, Protocol, Union

from app.acwm.schemas import Answer
from app.generation.providers.base import (
    LLMProviderError,
    ProviderConfigurationError,
    ProviderRequestError,
)

__all__ = [
    "ProviderName",
    "LLMProvider",
    "get_llm_provider",
    "LLMProviderError",
    "ProviderConfigurationError",
    "ProviderRequestError",
]

ProviderName = Union[
    Literal["mock"],
    Literal["openai"],
    Literal["google"],
    Literal["local"],
]

_SUPPORTED_PROVIDERS = ("mock", "openai", "google", "local")


class LLMProvider(Protocol):
    """Structural contract for every pluggable LLM provider."""

    name: str

    def is_available(self) -> bool:
        """Return ``True`` when the provider is configured (never probes the network)."""
        ...

    def generate(
        self,
        *,
        prompt: str,
        query: Optional[str] = None,
        context: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.0,
    ) -> Answer:
        """Generate an ``Answer`` from a fully assembled prompt."""
        ...


def get_llm_provider(settings: Any) -> LLMProvider:
    """Return the configured provider instance.

    ``settings`` is any object exposing ``llm_provider`` (typically
    ``app.utils.config.ACWMSettings``).  Missing/``None`` settings select the
    default ``mock`` provider.  Unknown names raise :class:`ValueError`.
    """
    provider_name = getattr(settings, "llm_provider", "mock")
    if provider_name is None:
        provider_name = "mock"
    provider_name = str(provider_name).strip().lower()

    if provider_name == "mock":
        from app.generation.providers.mock import MockProvider

        return MockProvider(settings=settings)

    if provider_name == "openai":
        from app.generation.providers.openai import OpenAIProvider

        return OpenAIProvider(settings=settings)

    if provider_name == "google":
        from app.generation.providers.google import GoogleProvider

        return GoogleProvider(settings=settings)

    if provider_name == "local":
        from app.generation.providers.local import LocalProvider

        return LocalProvider(settings=settings)

    raise ValueError(
        "Unknown LLM provider '{name}'. Supported providers: {supported}.".format(
            name=provider_name, supported=", ".join(_SUPPORTED_PROVIDERS)
        )
    )
