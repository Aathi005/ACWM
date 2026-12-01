"""Phase-1 VectorStore / VectorRecord / VectorMatch / ChunkMetadata contract.

`VectorStore` is a `@runtime_checkable` `typing.Protocol` (structural). No
FAISS/Chroma backend is required; no torch/sentence-transformers; no semantic
retrieval. Strict Python 3.9.6: `Optional`/`Union`/`List`/`Dict`/`Any`/
`Mapping`/`Tuple`/`Type`; no `X | Y`; no `list[`/`dict[`/`tuple[`/`type[`.
"""
from __future__ import annotations

import dataclasses
from typing import Optional, Protocol

import numpy as np

from app.vector_store.base import ChunkMetadata, VectorMatch, VectorRecord, VectorStore


def _metadata() -> ChunkMetadata:
    return ChunkMetadata(
        chunk_id="c1",
        doc_id="d1",
        doc_filename="doc.txt",
        chunk_index=0,
        page=1,
        token_count=3,
        section="intro",
        text="hello world",
    )


class _DummyVectorStore:
    """Minimal structural VectorStore implementation (not a real backend)."""

    def __init__(self) -> None:
        self.dimension = 384

    def build_index(self, embeddings, chunk_ids) -> None: ...
    def add_vectors(self, embeddings, chunk_ids) -> None: ...
    def remove_vectors(self, chunk_ids) -> None: ...
    def rebuild_index(self, embeddings, chunk_ids) -> None: ...
    def search(self, query_embedding, top_k=20):
        return []
    def get_vector(self, chunk_id):
        return None
    def get_vectors(self, chunk_ids):
        return np.zeros((0, self.dimension), dtype=np.float32)
    def pairwise_similarity(self, a, b) -> float:
        return 0.0
    def save_index(self, path=None) -> None: ...
    def load_index(self, path=None) -> bool:
        return False
    def clear(self) -> None: ...

    @property
    def index_size(self) -> int:
        return 0


def test_vector_store_is_runtime_checkable_protocol():
    assert issubclass(VectorStore, Protocol)
    assert getattr(VectorStore, "_is_runtime_protocol", False) is True
    assert getattr(VectorStore, "_is_protocol", False) is True


def test_vector_store_isinstance_structural():
    # runtime_checkable: structural isinstance.
    assert isinstance(_DummyVectorStore(), VectorStore) is True
    assert isinstance(object(), VectorStore) is False


def test_chunk_metadata_fields():
    m = _metadata()
    assert m.chunk_id == "c1"
    assert m.doc_id == "d1"
    assert m.doc_filename == "doc.txt"
    assert m.chunk_index == 0
    assert m.page == 1
    assert m.token_count == 3
    assert m.section == "intro"
    assert m.text == "hello world"
    # Minimal construction; optionals default.
    m2 = ChunkMetadata(chunk_id="c", doc_id="d", doc_filename="f", chunk_index=1)
    assert m2.page is None
    assert m2.section is None
    assert m2.token_count == 0
    assert m2.text == ""


def test_vector_record_frozen_dataclass():
    emb = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    rec = VectorRecord(chunk_id="c1", embedding=emb, metadata=_metadata())
    assert dataclasses.is_dataclass(rec)
    assert rec.chunk_id == "c1"
    assert rec.embedding is emb
    assert rec.metadata.chunk_id == "c1"
    assert isinstance(rec.embedding, np.ndarray)
    # frozen=True
    assert dataclasses.fields(VectorRecord)  # has fields
    try:
        rec.chunk_id = "x"  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError("VectorRecord should be frozen")


def test_vector_match_fields():
    vm = VectorMatch(chunk_id="c1", score=0.9, metadata=_metadata(), position=0)
    assert dataclasses.is_dataclass(vm)
    assert vm.chunk_id == "c1"
    assert vm.score == 0.9
    assert vm.metadata.chunk_id == "c1"
    assert vm.position == 0
    # position default 0
    vm2 = VectorMatch(chunk_id="c1", score=0.1, metadata=_metadata())
    assert vm2.position == 0
