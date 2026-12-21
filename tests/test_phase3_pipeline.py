"""Phase 3 — full 8-stage pipeline integration tests.

Uses an injected deterministic ``StubEncoder`` (hash-bag vectors, dimension 16)
so no model is downloaded and nothing is persisted: the retriever's store path
always points inside ``tmp_path`` and the pipeline never calls ``save_index``.

Strict Python 3.9.6: ``from __future__ import annotations`` plus ``typing``;
no ``X | Y`` and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from app.acwm.budget import BudgetEstimator
from app.acwm.pipeline import ACWMPipeline
from app.acwm.query_analysis import QueryAnalyzer
from app.acwm.schemas import PipelineResult
from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.chunker import Chunk
from app.utils.config import ACWMSettings
from app.utils.logging_utils import PIPELINE_STAGES

QUERY = "What dataset was used for evaluation?"

_DOC_TEXTS = [
    "ACWM uses an adaptive context budget to reduce token usage in retrieval augmented generation.",
    "The evaluation dataset was QASPER with five hundred twelve token chunks and sixty four overlap.",
    "Hybrid relevance ranking combines semantic similarity lexical overlap and informativeness.",
    "Diversity aware selection applies maximal marginal relevance with a lambda of zero point five.",
    "Conditional extractive compression runs only when the selected context exceeds the budget.",
    "Baselines include fixed top k RAG full context input and re-ranked retrieval.",
    "The retained context is reordered into document order before the answer is generated.",
    "Token reduction is measured relative to the fixed top k baseline.",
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


class ExplodingProvider:
    """Provider that must never be reached when ``skip_generation=True``."""

    name = "exploding"

    def is_available(self) -> bool:
        return True

    def generate(self, **kwargs: Any) -> Any:  # pragma: no cover - must not run
        raise AssertionError("LLM provider must not be called")


def _settings(tmp_path: Any) -> ACWMSettings:
    return ACWMSettings(vector_store_path=str(tmp_path / "vector_store"))


def _chunks() -> List[Chunk]:
    chunks: List[Chunk] = []
    for index, text in enumerate(_DOC_TEXTS):
        doc_id = "doc-a" if index < 4 else "doc-b"
        chunks.append(
            Chunk(
                chunk_id="c{0}".format(index),
                doc_id=doc_id,
                doc_filename="{0}.txt".format(doc_id),
                text=text,
                page_num=1 + (index % 2),
                position=index % 4,
                token_count=24,
            )
        )
    return chunks


def _lookup(chunks: List[Chunk]) -> Dict[str, Chunk]:
    return {chunk.chunk_id: chunk for chunk in chunks}


def _embedding_service(dim: int = 16) -> EmbeddingService:
    return EmbeddingService(model=StubEncoder(dim=dim), dimension=dim)


def _pipeline(
    tmp_path: Any,
    provider: Optional[Any] = None,
    embedding_service: Optional[EmbeddingService] = None,
) -> ACWMPipeline:
    return ACWMPipeline(
        _settings(tmp_path),
        embedding_service=embedding_service
        if embedding_service is not None
        else _embedding_service(),
        provider=provider,
    )


# ---------------------------------------------------------------------------
# Index lifecycle
# ---------------------------------------------------------------------------


def test_initialize_retrieval_builds_both_indexes(tmp_path: Any):
    pipeline = _pipeline(tmp_path)
    chunks = _chunks()

    assert pipeline.initialize_retrieval(chunks) is None
    assert pipeline.is_initialized is True
    assert pipeline.vector_retriever.index_size == len(chunks)
    assert pipeline.lexical_retriever.index_size == len(chunks)
    assert pipeline.candidate_retriever.candidate_pool_size == 20


# ---------------------------------------------------------------------------
# run() contract
# ---------------------------------------------------------------------------


def test_run_records_all_eight_stage_timings(tmp_path: Any):
    pipeline = _pipeline(tmp_path)
    chunks = _chunks()
    pipeline.initialize_retrieval(chunks)

    result = pipeline.run(QUERY, _lookup(chunks), skip_generation=True)

    assert isinstance(result, PipelineResult)
    assert result.query == QUERY
    assert list(result.timing.keys()) == list(PIPELINE_STAGES)
    assert len(result.timing) == 8
    for stage, elapsed in result.timing.items():
        assert isinstance(elapsed, float), "{0} timing is not a float".format(stage)
        assert elapsed >= 0.0
    assert result.answer is None
    assert result.metadata["generated"] is False
    assert result.metadata["skip_generation"] is True


def test_skip_generation_never_calls_the_provider(tmp_path: Any):
    provider = ExplodingProvider()
    pipeline = _pipeline(tmp_path, provider=provider)
    assert pipeline.provider is provider
    chunks = _chunks()
    pipeline.initialize_retrieval(chunks)

    result = pipeline.run(QUERY, _lookup(chunks), skip_generation=True)

    assert isinstance(result, PipelineResult)
    assert result.answer is None
    assert result.metadata["generated"] is False


def test_run_generates_with_the_mock_provider(tmp_path: Any):
    pipeline = _pipeline(tmp_path)
    chunks = _chunks()
    pipeline.initialize_retrieval(chunks)

    result = pipeline.run(QUERY, _lookup(chunks), skip_generation=False)

    assert result.answer is not None
    assert result.answer.is_mock is True
    assert result.answer.provider == "mock"
    assert result.answer.answer.strip() != ""
    assert result.metadata["generated"] is True


# ---------------------------------------------------------------------------
# End-to-end coherence
# ---------------------------------------------------------------------------


def test_end_to_end_stage_coherence(tmp_path: Any):
    pipeline = _pipeline(tmp_path)
    chunks = _chunks()
    pipeline.initialize_retrieval(chunks)

    result = pipeline.run(QUERY, _lookup(chunks), skip_generation=True)

    expected_type = QueryAnalyzer(pipeline.settings).analyze(QUERY).query_type
    assert result.query_analysis.query_type is expected_type
    assert 256 <= result.budget_estimate.budget_tokens <= 2048
    assert (
        result.budget_estimate.budget_min
        <= result.budget_estimate.budget_tokens
        <= result.budget_estimate.budget_max
    )

    assert len(result.scored_passages) <= pipeline.settings.candidate_pool_size
    assert result.scored_passages != []
    hybrid_scores = [p.hybrid_score for p in result.scored_passages]
    assert hybrid_scores == sorted(hybrid_scores, reverse=True)

    assert result.selection_result.selected_passages != []
    assert result.selection_result.budget_tokens == result.budget_estimate.budget_tokens

    pairs = [
        (p.doc_id, p.position) for p in result.assembled_context.passages
    ]
    assert pairs == sorted(pairs)
    assert [p.original_order for p in result.assembled_context.passages] == list(
        range(len(pairs))
    )
    assert result.metadata["selected_count"] == len(
        result.selection_result.selected_passages
    )
    assert result.metadata["context_passage_count"] == len(
        result.assembled_context.passages
    )
    assert result.metadata["embedding_fallback"] is False


def test_empty_corpus_returns_a_valid_result(tmp_path: Any):
    pipeline = _pipeline(tmp_path)

    assert pipeline.initialize_retrieval([]) is None
    result = pipeline.run("q", {}, skip_generation=False)

    assert isinstance(result, PipelineResult)
    assert len(result.timing) == 8
    assert list(result.timing.keys()) == list(PIPELINE_STAGES)
    assert result.answer is None
    assert result.metadata["generated"] is False
    assert result.selection_result.selected_passages == []
    assert result.selection_result.total_tokens == 0
    assert result.assembled_context.context_text == ""
    assert result.compression_result.was_compressed is False


def test_forced_compression_marks_over_budget(tmp_path: Any):
    pipeline = _pipeline(tmp_path)
    chunks = _chunks()
    pipeline.initialize_retrieval(chunks)

    # ``_env_file=None`` keeps the test hermetic: a developer's local .env
    # (e.g. BUDGET_MIN_TOKENS=256) would otherwise outrank these kwargs.
    tight_settings = ACWMSettings(
        _env_file=None,
        budget_min_tokens=8,
        budget_max_tokens=8,
        vector_store_path=str(tmp_path / "tight_store"),
    )
    pipeline.budget_estimator = BudgetEstimator(tight_settings)

    result = pipeline.run(QUERY, _lookup(chunks), skip_generation=True)

    assert result.budget_estimate.budget_tokens == 8
    assert result.selection_result.total_tokens > 8
    assert result.metadata["over_budget"] is True
    assert result.compression_result.was_compressed is True
    assert result.compression_result.compressed_tokens <= 8
    assert result.compression_result.original_tokens > 8


# ---------------------------------------------------------------------------
# Embedding fallback reporting
# ---------------------------------------------------------------------------


def test_embedding_fallback_flags(tmp_path: Any, monkeypatch: pytest.MonkeyPatch):
    stub_service = _embedding_service()
    assert stub_service.is_fallback is False
    assert stub_service.is_mock is False

    # Force the sentence-transformers import to fail, regardless of install state.
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    fallback_service = EmbeddingService()
    assert fallback_service.is_fallback is True
    assert fallback_service.is_mock is True

    pipeline = _pipeline(tmp_path, embedding_service=fallback_service)
    chunks = _chunks()
    pipeline.initialize_retrieval(chunks)
    result = pipeline.run(QUERY, _lookup(chunks), skip_generation=True)

    assert pipeline.embedding_service.is_fallback is True
    assert result.metadata["embedding_fallback"] == (
        pipeline.embedding_service.is_fallback
    )
    assert result.metadata["embedding_fallback"] is True


def test_metadata_embedding_fallback_false_for_stub_encoder(tmp_path: Any):
    pipeline = _pipeline(tmp_path)
    chunks = _chunks()
    pipeline.initialize_retrieval(chunks)
    result = pipeline.run(QUERY, _lookup(chunks), skip_generation=True)

    assert pipeline.embedding_service.is_fallback is False
    assert result.metadata["embedding_fallback"] is False
    assert result.metadata["embedding_fallback"] == (
        pipeline.embedding_service.is_fallback
    )


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_two_runs_are_deterministic(tmp_path: Any):
    chunks = _chunks()
    lookup = _lookup(chunks)

    first_pipeline = _pipeline(tmp_path / "run-1")
    first_pipeline.initialize_retrieval(chunks)
    first = first_pipeline.run(QUERY, lookup, skip_generation=True)

    second_pipeline = _pipeline(tmp_path / "run-2")
    second_pipeline.initialize_retrieval(chunks)
    second = second_pipeline.run(QUERY, lookup, skip_generation=True)

    assert first.assembled_context.original_order == (
        second.assembled_context.original_order
    )
    assert [p.chunk_id for p in first.scored_passages] == [
        p.chunk_id for p in second.scored_passages
    ]
    assert [p.chunk_id for p in first.selection_result.selected_passages] == [
        p.chunk_id for p in second.selection_result.selected_passages
    ]
    assert first.compression_result.was_compressed is False
    assert second.compression_result.was_compressed is False
