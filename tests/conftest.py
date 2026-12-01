"""Shared pytest fixtures for ACWM Phase-1 contract tests.

Strict Python 3.9.6: no ``X | Y`` unions, no ``list[``/``dict[``/``tuple[``/
``type[`` builtin generics. ``Optional``/``Union``/``List``/``Dict`` from
``typing`` only.

Every test runs with ``LLM_PROVIDER=mock``. Cached settings
(``app.utils.config.get_settings``) and backend global state
(``app.backend.main._state``) are reset around each test.
"""
from __future__ import annotations

import os

import pytest

os.environ["LLM_PROVIDER"] = "mock"

from app.utils.config import get_settings  # noqa: E402


def _clear_backend_state() -> None:
    """Clear ``app.backend.main._state`` if the backend module is importable."""
    try:
        import app.backend.main as backend_main
    except Exception:  # pragma: no cover - backend must import, but be safe
        return
    state = getattr(backend_main, "_state", None)
    if isinstance(state, dict):
        state.clear()


@pytest.fixture(autouse=True)
def reset_settings():
    """Reset cached settings and backend state around each test."""
    os.environ["LLM_PROVIDER"] = "mock"
    get_settings.cache_clear()
    _clear_backend_state()
    yield
    get_settings.cache_clear()
    _clear_backend_state()
