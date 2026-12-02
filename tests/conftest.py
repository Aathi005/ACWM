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
from pathlib import Path
from typing import Dict, Set, Tuple

import pytest

os.environ["LLM_PROVIDER"] = "mock"

from app.utils.config import get_settings  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_DATA_DIR = PROJECT_ROOT / "data"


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


# ── Phase-4 backend fixtures ────────────────────────────────────────
def _reset_backend() -> None:
    """Drop the cached settings object and all backend global state."""
    get_settings.cache_clear()
    _clear_backend_state()


def _repo_data_snapshot() -> Set[Tuple[str, int]]:
    """Return ``{(relative path, size)}`` for every file under ``data/``."""
    if not REPO_DATA_DIR.exists():
        return set()
    return {
        (str(path.relative_to(PROJECT_ROOT)), path.stat().st_size)
        for path in REPO_DATA_DIR.rglob("*")
        if path.is_file()
    }


@pytest.fixture()
def repo_data_guard():
    """Fail the test when it writes into the repository ``data/`` tree.

    Returns the snapshot callable so a test can also assert explicitly that
    its own flow left ``data/`` untouched.
    """
    before = _repo_data_snapshot()
    yield _repo_data_snapshot
    after = _repo_data_snapshot()
    assert after == before, (
        "test wrote into the repository data/ directory: added={added} "
        "removed={removed}".format(
            added=sorted(after - before), removed=sorted(before - after)
        )
    )


@pytest.fixture()
def backend_env(monkeypatch, tmp_path):
    """Redirect every backend storage path into ``tmp_path``.

    The environment is set *before* ``get_settings`` and
    ``app.backend.main._state`` are cleared, so no endpoint can ever touch the
    repository ``data/`` directory. Directories are intentionally *not*
    created here: the app lifespan is responsible for that.
    """
    paths: Dict[str, Path] = {
        "DOCUMENTS_PATH": tmp_path / "documents",
        "PROCESSED_PATH": tmp_path / "processed",
        "VECTOR_STORE_PATH": tmp_path / "vector_store",
        "EXPERIMENTS_PATH": tmp_path / "experiments",
        "QASPER_PATH": tmp_path / "qasper",
    }
    for name, path in paths.items():
        monkeypatch.setenv(name, str(path))
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "10")
    _reset_backend()
    yield paths
    _reset_backend()


@pytest.fixture()
def api_client(backend_env):
    """``TestClient`` with the app lifespan active and state isolated."""
    from fastapi.testclient import TestClient

    import app.backend.main as backend_main

    with TestClient(backend_main.app) as client:
        yield client
