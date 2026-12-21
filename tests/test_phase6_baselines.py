"""Phase 6 — evaluation baselines (``app.baselines``) against one live pipeline.

Every test builds the eight-chunk deterministic corpus from
``tests.phase6_fixtures`` and runs a real :class:`ACWMPipeline` (stub encoder,
mock provider) that is initialised once with that corpus. Nothing is written
outside ``tmp_path``; no file, model or network is touched.

The per-method ``method_uses_mmr`` / ``method_uses_adaptive_budget`` /
``method_uses_compression`` flags are emitted by the backend response builder
(see ``test_phase6_query_methods.py``). Here we assert the underlying facts the
``BaselineResult`` itself publishes, so a future regression in either layer is
caught.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import pytest

from app.baselines.base import BaselineResult, BaseBaseline
from app.baselines.registry import (
    DEFAULT_METHODS,
    METHOD_CLASSES,
    get_baseline,
    is_supported_method,
)
from tests.phase6_fixtures import (
    QUERY,
    chunk_lookup,
    document_order_ids,
    initialized_pipeline,
    make_chunks,
    make_settings,
)

pytestmark = pytest.mark.usefixtures("repo_data_guard")

#: Baselines that must never publish compression numbers or an MMR stage.
UNCOMPRESSED_METHODS = ("fixed_topk", "full_context", "reranked")


# ── Registry contract ───────────────────────────────────────────────
def test_default_methods_match_the_locked_comparison_order():
    assert DEFAULT_METHODS == (
        "acwm",
        "fixed_topk",
        "full_context",
        "reranked",
        "fixed_compression",
    )
    assert tuple(METHOD_CLASSES) == DEFAULT_METHODS
    for method in DEFAULT_METHODS:
        assert is_supported_method(method) is True
        assert is_supported_method("  {0}  ".format(method.upper())) is True
    for rejected in ("", "   ", "topk", "acwm2", None, 5):
        assert is_supported_method(rejected) is False


@pytest.mark.parametrize("method", DEFAULT_METHODS)
def test_get_baseline_binds_a_fresh_instance_per_method(tmp_path, method):
    pipeline = initialized_pipeline(tmp_path)
    settings = make_settings(tmp_path)

    first = get_baseline(method, settings, pipeline)
    second = get_baseline(method, settings, pipeline)

    assert isinstance(first, BaseBaseline)
    assert first.name == method
    assert first.settings is settings
    assert first.pipeline is pipeline
    assert first is not second


@pytest.mark.parametrize("bad", ["nope", "", "   ", "top-k", None])
def test_unknown_method_raises_value_error_listing_the_five(tmp_path, bad):
    pipeline = initialized_pipeline(tmp_path)
    settings = make_settings(tmp_path)

    with pytest.raises(ValueError) as excinfo:
        get_baseline(bad, settings, pipeline)

    message = str(excinfo.value)
    assert "Unknown method" in message
    for method in DEFAULT_METHODS:
        assert method in message


# ── Result contract (one real run per method) ────────────────────────
@pytest.mark.parametrize("method", DEFAULT_METHODS)
def test_every_method_returns_a_complete_baseline_result(tmp_path, method):
    chunks = make_chunks()
    pipeline = initialized_pipeline(tmp_path, chunks=chunks)
    settings = make_settings(tmp_path)
    lookup = chunk_lookup(chunks)

    result = get_baseline(method, settings, pipeline).run(QUERY, lookup)

    assert isinstance(result, BaselineResult)
    assert result.method == method
    assert result.query == QUERY
    assert result.passage_ids, "{0} retained no passages".format(method)
    assert len(result.passage_ids) == len(result.passages)
    assert [passage.chunk_id for passage in result.passages] == result.passage_ids
    assert result.context_tokens >= 0
    assert result.context_text.strip()
    assert result.latency_ms >= 0

    assert isinstance(result.metadata["embedding_fallback"], bool)
    assert isinstance(result.metadata["is_mock"], bool)
    assert result.metadata["is_mock"] is True
    assert result.metadata["provider"] == "mock"
    assert result.metadata["latency_ms"] == result.latency_ms

    # The mock provider answers deterministically; nothing was fabricated.
    assert result.answer is not None
    assert result.answer.is_mock is True
    assert result.answer.answer.strip()

    # Only ids that exist in the corpus may appear.
    assert set(result.passage_ids) <= set(lookup)
    assert set(result.retrieved_ids) <= set(lookup)


def test_mock_and_fallback_flags_reflect_the_pipeline(tmp_path):
    chunks = make_chunks()
    injected = initialized_pipeline(tmp_path, chunks=chunks)
    settings = make_settings(tmp_path)
    lookup = chunk_lookup(chunks)

    stubbed = get_baseline("fixed_topk", settings, injected).run(QUERY, lookup)
    # The deterministic StubEncoder is an injected encoder, not the fallback.
    assert stubbed.metadata["embedding_fallback"] is False
    assert stubbed.metadata["is_mock"] is True

    # The stock service reports whatever its own ``is_fallback`` flag says; the
    # result metadata must mirror that flag exactly (never guess or hard-code).
    from app.acwm.pipeline import ACWMPipeline

    plain_pipeline = ACWMPipeline(make_settings(tmp_path))
    assert isinstance(plain_pipeline.embedding_service.is_fallback, bool)
    plain_pipeline.initialize_retrieval(chunks)
    plain = get_baseline("fixed_topk", settings, plain_pipeline).run(QUERY, lookup)
    assert (
        plain.metadata["embedding_fallback"]
        is plain_pipeline.embedding_service.is_fallback
    )


def test_baselines_never_publish_mmr_or_adaptive_budget_results(tmp_path):
    chunks = make_chunks()
    pipeline = initialized_pipeline(tmp_path, chunks=chunks)
    settings = make_settings(tmp_path)
    lookup = chunk_lookup(chunks)

    for method in UNCOMPRESSED_METHODS:
        metadata = get_baseline(method, settings, pipeline).run(QUERY, lookup).metadata
        lowered = {str(key).lower() for key in metadata}
        assert not any("mmr" in key for key in lowered), (method, lowered)
        assert "compressed" not in metadata, (method, metadata.get("compressed"))
        assert "compression_budget_tokens" not in metadata

    fixed = get_baseline("fixed_compression", settings, pipeline).run(QUERY, lookup)
    assert isinstance(fixed.metadata["compressed"], bool)
    # Fixed (not adaptive) compression budget and top-k are recorded verbatim.
    assert fixed.metadata["compression_budget_tokens"] == 512
    assert fixed.metadata["top_k"] == 10
    assert fixed.metadata["strategy"] == "hybrid_rerank_fixed_compression"


def test_full_context_keeps_every_chunk_in_document_order(tmp_path):
    chunks = make_chunks()
    pipeline = initialized_pipeline(tmp_path, chunks=chunks)
    settings = make_settings(tmp_path)
    lookup = chunk_lookup(chunks)

    result = get_baseline("full_context", settings, pipeline).run(QUERY, lookup)

    expected = document_order_ids(chunks)
    assert result.passage_ids == expected
    assert sorted(result.passage_ids) == sorted(lookup)
    # Assembly sums the explicit per-passage token counts it was given.
    assert result.context_tokens == sum(chunk.token_count for chunk in chunks)


def test_acwm_passage_ids_equal_the_assembled_original_order(tmp_path):
    chunks = make_chunks()
    pipeline = initialized_pipeline(tmp_path, chunks=chunks)
    settings = make_settings(tmp_path)
    lookup = chunk_lookup(chunks)

    result = get_baseline("acwm", settings, pipeline).run(QUERY, lookup)
    direct = pipeline.run(QUERY, lookup, skip_generation=True)

    assert result.passage_ids == list(direct.assembled_context.original_order)
    assert result.passage_ids == [passage.chunk_id for passage in result.passages]
    assert result.context_tokens == direct.assembled_context.total_tokens

    ordered_keys = [
        (chunk.doc_id, chunk.position, chunk.chunk_id)
        for chunk in chunks
        if chunk.chunk_id in set(result.passage_ids)
    ]
    assert result.passage_ids == [key[2] for key in sorted(ordered_keys)]


def test_baselines_never_reinitialise_retrieval(tmp_path, monkeypatch):
    chunks = make_chunks()
    pipeline = initialized_pipeline(tmp_path, chunks=chunks)
    settings = make_settings(tmp_path)
    lookup = chunk_lookup(chunks)

    def explode(_chunks):
        raise AssertionError("a baseline must never call initialize_retrieval")

    monkeypatch.setattr(pipeline, "initialize_retrieval", explode, raising=True)

    for method in DEFAULT_METHODS:
        result = get_baseline(method, settings, pipeline).run(QUERY, lookup)
        assert isinstance(result, BaselineResult), method


def test_missing_chunks_are_never_invented(tmp_path):
    chunks = make_chunks()
    pipeline = initialized_pipeline(tmp_path, chunks=chunks)
    settings = make_settings(tmp_path)
    lookup = chunk_lookup(chunks)

    # An empty lookup hides the whole corpus from the four Phase-6 baselines:
    # they see nothing and must invent nothing.
    for method in ("fixed_topk", "full_context", "reranked", "fixed_compression"):
        result = get_baseline(method, settings, pipeline).run(QUERY, {})
        assert result.passage_ids == [], method
        assert result.passages == []
        assert result.context_tokens == 0
        assert result.context_text == ""

    # ACWM deliberately merges the corpus it was initialised with, so it still
    # answers -- but only with real, existing chunk ids.
    acwm = get_baseline("acwm", settings, pipeline).run(QUERY, {})
    assert acwm.passage_ids
    assert set(acwm.passage_ids) <= set(lookup)


def test_skip_generation_never_calls_the_provider(tmp_path):
    chunks = make_chunks()
    pipeline = initialized_pipeline(tmp_path, chunks=chunks)
    settings = make_settings(tmp_path)
    lookup = chunk_lookup(chunks)

    for method in DEFAULT_METHODS:
        result = get_baseline(method, settings, pipeline).run(
            QUERY, lookup, skip_generation=True
        )
        assert result.answer is None, method
        assert result.context_text.strip(), method
        assert result.passage_ids, method


def test_chunk_model_is_the_one_used_by_the_fixture():
    from app.ingestion.chunker import Chunk

    chunks = make_chunks()
    assert len(chunks) == 8
    assert all(isinstance(chunk, Chunk) for chunk in chunks)
    assert all(chunk.token_count > 0 for chunk in chunks)
