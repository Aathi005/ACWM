"""Pluggable LLM provider contract for ACWM Phase 1.

Only the deterministic mock provider is implemented in Phase 1.  Other
provider names are accepted by configuration but raise ``NotImplementedError``
until their Phase-2 adapters are added.

Python 3.9.6 compatible: ``Optional``/``Union``/``List``/``Dict``/``Any``/
``Literal`` from ``typing``; no PEP 604 union syntax; no built-in generic
subscripting.
"""

from typing import Any, Literal, Optional, Protocol, Union

from app.acwm.schemas import Answer

__all__ = [
    "ProviderName",
    "LLMProvider",
    "get_llm_provider",
]

ProviderName = Union[
    Literal["mock"],
    Literal["openai"],
    Literal["google"],
    Literal["local"],
]


class LLMProvider(Protocol):
    """Structural contract for every pluggable LLM provider."""

    name: str

    def is_available(self) -> bool:
        """Return ``True`` when the provider can serve requests."""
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
    Phase-1 default ``mock`` provider.  ``openai``/``google``/``local`` are
    intentionally not implemented in Phase 1 and raise ``NotImplementedError``.
    """
    provider_name = getattr(settings, "llm_provider", "mock")
    if provider_name is None:
        provider_name = "mock"

    if provider_name == "mock":
        from app.generation.providers.mock import MockProvider

        return MockProvider(settings=settings)

    if provider_name in ("openai", "google", "local"):
        raise NotImplementedError(
            "LLM provider '{name}' is not implemented in Phase 1; "
            "use LLM_PROVIDER=mock.".format(name=provider_name)
        )

    raise ValueError(
        "Unknown LLM provider '{name}'. Supported Phase-1 provider: 'mock'.".format(
            name=provider_name
        )
    )
