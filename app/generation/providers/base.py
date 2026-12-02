"""Shared helpers and error types for the pluggable LLM provider adapters.

The adapters speak HTTP directly (via ``httpx``) so that the ``openai`` and
``google-generativeai`` SDKs are *optional* dependencies.  ``httpx`` itself is
imported lazily inside :func:`make_client` so that this module can be imported
even when the transport is unavailable (e.g. a minimal deployment that only
uses the deterministic ``mock`` provider).

This module intentionally imports only :class:`app.acwm.schemas.Answer` at
module scope (plus the standard library) to avoid import cycles with
``app.generation.llm_interface``.

Python 3.9.6 compatible: no PEP 604 unions, no built-in generic subscripting.
"""

from typing import Any, Optional

from app.acwm.schemas import Answer

__all__ = [
    "LLMProviderError",
    "ProviderConfigurationError",
    "ProviderRequestError",
    "setting",
    "make_client",
    "close_client",
    "status_code",
    "response_excerpt",
    "response_json",
    "int_or_none",
]


class LLMProviderError(RuntimeError):
    """Base class for every recoverable provider failure."""


class ProviderConfigurationError(LLMProviderError):
    """Raised when a provider is selected but not configured (e.g. no key)."""


class ProviderRequestError(LLMProviderError):
    """Raised when a provider request fails or returns an unusable response."""


def setting(settings: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a settings object or mapping.

    Accepts either an attribute-style settings object (``ACWMSettings``) or a
    plain mapping.  Missing values yield ``default``.
    """
    if settings is None:
        return default
    if isinstance(settings, dict) or hasattr(settings, "get"):
        try:
            value = settings.get(name, default)
        except Exception:  # noqa: BLE001 - defensive against exotic mappings
            value = default
        return default if value is None else value
    return getattr(settings, name, default)


def make_client(settings: Any) -> Any:
    """Return ``(client, owned)`` where ``owned`` marks a client we must close.

    A caller-supplied ``client`` is reused and never closed here.  When no
    client is supplied a fresh :class:`httpx.Client` is created with the
    configured ``request_timeout_seconds`` (default ``30.0``).  If ``httpx`` is
    not installed a :class:`ProviderConfigurationError` is raised.
    """
    try:
        import httpx  # noqa: F401
    except ImportError as exc:  # pragma: no cover - httpx is a core dependency
        raise ProviderConfigurationError(
            "HTTP transport is unavailable: the 'httpx' package is required for "
            "non-mock LLM providers. Install it or use LLM_PROVIDER=mock."
        ) from exc

    timeout = setting(settings, "request_timeout_seconds", 30.0)
    try:
        timeout_value = float(timeout)
    except (TypeError, ValueError):
        timeout_value = 30.0
    if timeout_value <= 0:
        timeout_value = 30.0
    return httpx.Client(timeout=timeout_value), True


def close_client(client: Any) -> None:
    """Close *client* if it exposes ``close``; never raises."""
    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001 - closing is best-effort
            pass


def status_code(response: Any) -> int:
    """Return the integer HTTP status code of *response* (``0`` if unknown)."""
    try:
        return int(getattr(response, "status_code", 0) or 0)
    except (TypeError, ValueError):
        return 0


def response_excerpt(
    response: Any, limit: int = 300, secrets: Any = None
) -> str:
    """Return a short, secret-free excerpt of the response body."""
    try:
        text = getattr(response, "text", "") or ""
    except Exception:  # noqa: BLE001
        text = ""
    text = str(text).strip().replace("\n", " ")
    if secrets:
        for secret in secrets:
            secret = str(secret or "")
            if len(secret) >= 4:
                text = text.replace(secret, "[REDACTED]")
    if len(text) > limit:
        text = text[:limit] + "..."
    return text


def response_json(response: Any, provider_name: str, secrets: Any = None) -> Any:
    """Parse ``response.json()`` or raise a clean :class:`ProviderRequestError`."""
    try:
        return response.json()
    except Exception as exc:  # noqa: BLE001 - malformed provider payload
        raise ProviderRequestError(
            "{name} provider returned an unparsable response body: {excerpt}".format(
                name=provider_name,
                excerpt=response_excerpt(response, secrets=secrets) or "<empty>",
            )
        ) from exc


def int_or_none(value: Any) -> Optional[int]:
    """Coerce *value* to ``int`` or return ``None`` when not numeric."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
