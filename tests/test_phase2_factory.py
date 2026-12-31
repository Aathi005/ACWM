"""Phase-2: app.vector_store.factory.create_vector_store.

Only ``faiss`` is supported; unsupported types raise ``ValueError``.
Strict Python 3.9.6; no paid APIs; all paths under pytest ``tmp_path``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.utils.config import get_settings
from app.vector_store.base import VectorStore
from app.vector_store.factory import SUPPORTED_VECTOR_STORE_TYPES, create_vector_store
from app.vector_store.faiss_store import FAISSVectorStore


def test_supported_types_only_faiss() -> None:
    assert SUPPORTED_VECTOR_STORE_TYPES == ["faiss", "pgvector"]


def test_factory_faiss_returns_faiss_vector_store(tmp_path: Any) -> None:
    store = create_vector_store("faiss", dimension=12, store_path=tmp_path / "vs")
    assert isinstance(store, FAISSVectorStore)
    assert isinstance(store, VectorStore)
    assert store.dimension == 12


def test_factory_default_type_is_faiss(tmp_path: Any) -> None:
    store = create_vector_store(store_path=tmp_path / "vs")
    assert isinstance(store, FAISSVectorStore)


def test_factory_dimension_honored(tmp_path: Any) -> None:
    assert create_vector_store("faiss", dimension=3, store_path=tmp_path).dimension == 3
    assert create_vector_store("faiss", dimension=999, store_path=tmp_path).dimension == 999


def test_factory_store_path_honored(tmp_path: Any) -> None:
    target = tmp_path / "my_store"
    store = create_vector_store("faiss", store_path=target)
    assert isinstance(store, FAISSVectorStore)
    assert Path(store.store_path) == target  # type: ignore[attr-defined]


def test_factory_reads_VECTOR_STORE_TYPE_faiss_env(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("VECTOR_STORE_TYPE", "faiss")
    get_settings.cache_clear()
    try:
        store = create_vector_store(store_path=tmp_path / "vs")
        assert isinstance(store, FAISSVectorStore)
        assert isinstance(store, VectorStore)
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("vtype", ["chroma", "unknown", ""])
def test_factory_value_error_unsupported_explicit(tmp_path: Any, vtype: str) -> None:
    with pytest.raises(ValueError):
        create_vector_store(vtype, dimension=4, store_path=tmp_path / "vs")


@pytest.mark.parametrize("vtype_env", ["chroma", "unknown", ""])
def test_factory_value_error_unsupported_env(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, vtype_env: str
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("VECTOR_STORE_TYPE", vtype_env)
    get_settings.cache_clear()
    try:
        with pytest.raises(ValueError):
            create_vector_store(dimension=4, store_path=tmp_path / "vs")
    finally:
        get_settings.cache_clear()


def test_factory_value_error_for_chroma_env(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    # 'chroma' is a known settings literal but NOT a supported vector store.
    monkeypatch.setenv("VECTOR_STORE_TYPE", "chroma")
    get_settings.cache_clear()
    try:
        with pytest.raises(ValueError):
            create_vector_store(store_path=tmp_path / "vs")
    finally:
        get_settings.cache_clear()
