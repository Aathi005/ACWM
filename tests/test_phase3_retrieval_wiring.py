"""Phase 3 — retrieval wiring tests (Vector / Lexical / Candidate retrievers).

Small and deterministic: embeddings are injected through a hash-bag stub
encoder and every vector store lives under ``tmp_path`` (the pipeline does not
persist indexes, and these tests never call ``save_index``).

Strict Python 3.9.6: ``from __future__ import annotations`` plus ``typing``;
no ``X | Y`` and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

from typing import Any, List

import numpy as np
import pytest

from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.chunker import Chunk
from app.retrieval.candidate_retriever import CandidatePassage, CandidateRetriever
from app.retrieval.lexical_retriever import LexicalRetriever
from app.retrieval.vector_retriever import VectorRetriever, metadata_from_chunk
from app.vector_store.faiss_store import FAISSVectorStore

QUERY = "How does the adaptive context budget reduce token usage?"

_TEXTS = [
    "ACWM uses an adaptive context budget to reduce token usage in retrieval.",
    "The evaluation dataset was QASPER with five hundred twelve token chunks.",
    "Hybrid relevance ranking combines semantic similarity and lexical overlap.",
    "Diversity aware selection applies maximal marginal relevance to the pool.",
    "Conditional extractive compression runs only when the context exceeds budget.",
    "Baselines include fixed top k RAG and re-ranked retrieval.",
]


class StubEncoder:
    """Signed hash-bag encoder: deterministic, offline, dimension configurable."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts: Any, **kwargs: Any) -> np.ndarray:
        out = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for word in str(text).lower().split():
                vec[abs(hash(word)) % self.dim] += 1.0 if hash(word) % 2 == 0 else -1.0
            norm = float(np.linalg.norm(vec))
            out.append(vec / norm if norm > 0 else vec)
        return np.asarray(out, dtype=np.float32)


def _chunks() -> List[Chunk]:
    return [
        Chunk(
            chunk_id="ch{0}".format(index),
            doc_id="doc-{0}".format(index % 2),
            doc_filename="doc{0}.txt".format(index % 2),
            text=text,
            page_num=5 + index,
            position=index,
            token_count=10 + index,
        )
        for index, text in enumerate(_TEXTS)
    ]


def _lookup(chunks: List[Chunk]) -> dict:
    return {chunk.chunk_id: chunk for chunk in chunks}


# ---------------------------------------------------------------------------
# VectorRetriever
# ---------------------------------------------------------------------------


def test_vector_retriever_delegates_to_faiss_store(tmp_path: Any):
    retriever = VectorRetriever(dimension=4, store_path=tmp_path / "vector_store")
    assert isinstance(retriever.store, FAISSVectorStore)
    assert retriever.dimension == 4
    assert retriever.index_size == 0

    chunks = _chunks()[:3]
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.6, 0.8, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    retriever.build_from_chunks(chunks, embeddings)
    assert retriever.index_size == 3

    hits = retriever.search(embeddings[0], top_k=3)
    assert len(hits) == 3
    for hit in hits:
        assert isinstance(hit, tuple)
        assert len(hit) == 2
        assert isinstance(hit[0], str)
        assert isinstance(hit[1], float)
    assert hits[0][0] == "ch0"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-6)
    scores = [score for _cid, score in hits]
    assert scores == sorted(scores, reverse=True)
    assert [cid for cid, _score in hits] == ["ch0", "ch2", "ch1"]

    vector = retriever.get_vector("ch0")
    assert vector is not None
    assert vector.shape == (4,)

    stored_ch0 = retriever.get_vector("ch0")
    stored_ch2 = retriever.get_vector("ch2")
    assert stored_ch0 is not None and stored_ch2 is not None
    expected = float(np.dot(stored_ch0, stored_ch2))
    assert retriever.pairwise_similarity("ch0", "ch2") == pytest.approx(expected)
    assert retriever.pairwise_similarity("ch0", "missing") == 0.0


def test_metadata_from_chunk_maps_position_and_page():
    chunk = Chunk(
        chunk_id="ch-x",
        doc_id="doc-1",
        doc_filename="paper.pdf",
        text="some text",
        page_num=7,
        position=3,
        token_count=42,
    )
    metadata = metadata_from_chunk(chunk)

    assert metadata.chunk_id == "ch-x"
    assert metadata.doc_id == "doc-1"
    assert metadata.doc_filename == "paper.pdf"
    assert metadata.chunk_index == chunk.position == 3
    assert metadata.page == chunk.page_num == 7
    assert metadata.token_count == 42
    assert metadata.text == "some text"


# ---------------------------------------------------------------------------
# LexicalRetriever
# ---------------------------------------------------------------------------


def test_lexical_retriever_accepts_chunks_and_equivalent_dicts():
    chunks = _chunks()
    retriever = LexicalRetriever()
    retriever.build_index(chunks)

    assert retriever.index_size == len(chunks)
    hits = retriever.search(QUERY, top_k=3)
    assert len(hits) == 3
    scores = [score for _cid, score in hits]
    assert scores == sorted(scores, reverse=True)
    best_from_chunks = hits[0][0]
    assert best_from_chunks == "ch0"

    dict_retriever = LexicalRetriever()
    dict_retriever.build_index(
        [{"chunk_id": chunk.chunk_id, "text": chunk.text} for chunk in chunks]
    )
    assert dict_retriever.index_size == len(chunks)
    assert dict_retriever.search(QUERY, top_k=1)[0][0] == best_from_chunks


def test_lexical_retriever_empty_corpus():
    retriever = LexicalRetriever()
    retriever.build_index([])

    assert retriever.index_size == 0
    assert retriever.search(QUERY) == []
    assert retriever.search(QUERY, top_k=5) == []


# ---------------------------------------------------------------------------
# CandidateRetriever (Stage 3 merge)
# ---------------------------------------------------------------------------


def test_candidate_retriever_merges_semantic_and_lexical(tmp_path: Any):
    chunks = _chunks()
    lookup = _lookup(chunks)

    service = EmbeddingService(model=StubEncoder(dim=16), dimension=16)
    vector_retriever = VectorRetriever(
        dimension=16, store_path=tmp_path / "vector_store"
    )
    vector_retriever.build_from_chunks(
        chunks, service.embed_texts([chunk.text for chunk in chunks])
    )
    lexical_retriever = LexicalRetriever()
    lexical_retriever.build_index(chunks)

    retriever = CandidateRetriever(
        service, vector_retriever, lexical_retriever, candidate_pool_size=20
    )
    first = retriever.retrieve_candidates(QUERY, lookup)
    second = retriever.retrieve_candidates(QUERY, lookup)

    assert len(first) <= retriever.candidate_pool_size
    assert len(first) == len(chunks)
    for candidate in first:
        assert isinstance(candidate, CandidatePassage)
        assert 0.0 <= candidate.semantic_score <= 1.0
        assert 0.0 <= candidate.lexical_score <= 1.0

    lexical_best = lexical_retriever.search(QUERY, top_k=1)[0][0]
    assert lexical_best in [candidate.chunk_id for candidate in first]

    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert [c.semantic_score for c in first] == [c.semantic_score for c in second]
    assert [c.lexical_score for c in first] == [c.lexical_score for c in second]


def test_candidate_retriever_empty_lookup_returns_empty(tmp_path: Any):
    chunks = _chunks()
    service = EmbeddingService(model=StubEncoder(dim=16), dimension=16)
    vector_retriever = VectorRetriever(
        dimension=16, store_path=tmp_path / "vector_store"
    )
    vector_retriever.build_from_chunks(
        chunks, service.embed_texts([chunk.text for chunk in chunks])
    )
    lexical_retriever = LexicalRetriever()
    lexical_retriever.build_index(chunks)

    retriever = CandidateRetriever(
        service, vector_retriever, lexical_retriever, candidate_pool_size=20
    )
    assert retriever.retrieve_candidates(QUERY, {}) == []
