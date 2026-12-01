"""Phase 3 — Stage 5-6 (MMR selection), Stage 7 (compression), Stage 8 (assembly).

The MMR tests use purpose-built ``float32`` unit vectors in a real
``FAISSVectorStore`` (behind ``VectorRetriever``) so the assertions prove that
``Sim(p, p')`` is read from the *stored* vectors rather than recomputed by an
embedding model. No model, network or LLM is involved anywhere in this module.

Strict Python 3.9.6: ``from __future__ import annotations`` plus ``typing`` and
``re``; no ``X | Y`` and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import inspect
import re
from typing import Any, List

import numpy as np
import pytest

from app.acwm.assembly import ContextAssembler
from app.acwm.compression import ExtractiveCompressor
from app.acwm.mmr import MMRSelector
from app.acwm.schemas import ScoredPassage
from app.retrieval.vector_retriever import VectorRetriever
from app.utils.config import get_settings

QUERY = "What dataset was used for evaluation?"
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _passage(
    chunk_id: str,
    hybrid_score: float,
    token_count: int = 10,
    text: str = "passage text",
    doc_id: str = "doc-1",
    position: int = 0,
) -> ScoredPassage:
    return ScoredPassage(
        chunk_id=chunk_id,
        text=text,
        doc_id=doc_id,
        doc_filename="paper.pdf",
        token_count=token_count,
        hybrid_score=hybrid_score,
        position=position,
    )


def _sentences(text: str) -> List[str]:
    return [piece.strip() for piece in _SENTENCE_SPLIT.split(text) if piece.strip()]


@pytest.fixture()
def unit_vector_store(tmp_path: Any) -> VectorRetriever:
    """Real FAISS store with e1, near-duplicate e1b and orthogonal e2."""
    e1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    e1b = (0.99 * e1 + 0.01 * e2).astype(np.float32)

    retriever = VectorRetriever(dimension=4, store_path=tmp_path / "vector_store")
    chunks = [
        {"chunk_id": "dup1", "text": "first duplicate"},
        {"chunk_id": "dup2", "text": "second duplicate"},
        {"chunk_id": "unique", "text": "orthogonal passage"},
    ]
    retriever.build_from_chunks(chunks, np.stack([e1, e1b, e2], axis=0))
    return retriever


class CountingSimilarityStore:
    """Duck-typed MMR similarity source with no embedding API at all."""

    def __init__(self) -> None:
        self.calls = 0

    def pairwise_similarity(self, a: str, b: str) -> float:
        self.calls += 1
        return 0.5 if a != b else 1.0


# ---------------------------------------------------------------------------
# Stage 5-6 — MMR
# ---------------------------------------------------------------------------


def test_mmr_penalises_near_duplicates(unit_vector_store: VectorRetriever):
    passages = [
        _passage("dup1", 0.90),
        _passage("dup2", 0.89),
        _passage("unique", 0.60),
    ]
    selection = MMRSelector(lambda_param=0.5, settings=get_settings()).select(
        passages, 100, vector_store=unit_vector_store
    )

    selected_ids = [p.chunk_id for p in selection.selected_passages]
    assert selected_ids == ["dup1", "unique", "dup2"]
    assert selected_ids[1] == "unique"  # the near-duplicate is not second

    dup2 = selection.selected_passages[2]
    assert dup2.chunk_id == "dup2"
    assert dup2.redundancy_penalty is not None
    assert dup2.redundancy_penalty > 0.4
    assert selection.mmr_scores["dup2"] < 0.5

    # The penalty is exactly lambda * cosine of the *stored* vectors.
    stored_dup2 = unit_vector_store.get_vector("dup2")
    stored_dup1 = unit_vector_store.get_vector("dup1")
    assert stored_dup2 is not None and stored_dup1 is not None
    assert stored_dup2.shape == (4,)
    cosine = float(np.dot(stored_dup2, stored_dup1))
    assert selection.redundancy_penalties["dup2"] == pytest.approx(0.5 * cosine)
    assert dup2.mmr_score == pytest.approx(0.89 - 0.5 * cosine)


def test_mmr_uses_only_the_supplied_similarity_source():
    store = CountingSimilarityStore()
    passages = [
        _passage("a", 0.9),
        _passage("b", 0.8),
        _passage("c", 0.7),
    ]
    selection = MMRSelector(lambda_param=0.5, settings=get_settings()).select(
        passages, 100, vector_store=store
    )

    assert [p.chunk_id for p in selection.selected_passages] == ["a", "b", "c"]
    assert store.calls == 4  # 2 comparisons in round 2 + 2 in round 3
    # No re-embedding is possible through the MMR contract.
    for forbidden in ("embed_texts", "embed_query", "encode", "embedding_service"):
        assert not hasattr(store, forbidden)
    assert not hasattr(MMRSelector(settings=get_settings()), "embedding_service")
    assert "vector_store" in inspect.signature(MMRSelector.select).parameters


def test_mmr_stops_once_budget_is_reached():
    passages = [
        _passage("c1", 0.9, token_count=10),
        _passage("c2", 0.8, token_count=10),
        _passage("c3", 0.7, token_count=10),
    ]
    selection = MMRSelector(settings=get_settings()).select(passages, 15)

    assert len(selection.selected_passages) == 2
    assert [p.chunk_id for p in selection.selected_passages] == ["c1", "c2"]
    assert selection.total_tokens == 20
    assert selection.total_tokens >= 15  # boundary passage is kept
    assert selection.budget_tokens == 15


@pytest.mark.parametrize("bad_lambda", [-0.1, 1.1, 1.5, float("nan")])
def test_mmr_rejects_lambda_outside_unit_interval(bad_lambda: float):
    with pytest.raises(ValueError):
        MMRSelector(lambda_param=bad_lambda, settings=get_settings())


def test_mmr_lambda_zero_is_pure_relevance():
    passages = [
        _passage("low", 0.2),
        _passage("high", 0.9),
        _passage("mid", 0.5),
    ]
    selection = MMRSelector(lambda_param=0.0, settings=get_settings()).select(
        passages, 100
    )
    assert [p.chunk_id for p in selection.selected_passages] == ["high", "mid", "low"]
    assert all(penalty == 0.0 for penalty in selection.redundancy_penalties.values())


def test_mmr_lambda_one_penalises_hardest(unit_vector_store: VectorRetriever):
    def run(lam: float) -> Any:
        passages = [
            _passage("dup1", 0.90),
            _passage("dup2", 0.89),
            _passage("unique", 0.60),
        ]
        return MMRSelector(lambda_param=lam, settings=get_settings()).select(
            passages, 100, vector_store=unit_vector_store
        )

    soft = run(0.5)
    hard = run(1.0)
    assert hard.redundancy_penalties["dup2"] > soft.redundancy_penalties["dup2"]
    assert hard.redundancy_penalties["dup2"] == pytest.approx(1.0, abs=1e-3)
    # The diversity ordering survives the hardest penalty.
    assert [p.chunk_id for p in hard.selected_passages] == ["dup1", "unique", "dup2"]


def test_mmr_selection_rank_is_one_based():
    passages = [_passage("a", 0.9), _passage("b", 0.8)]
    selection = MMRSelector(settings=get_settings()).select(passages, 100)
    assert [p.selection_rank for p in selection.selected_passages] == [1, 2]


def test_mmr_empty_input_returns_empty_selection():
    selection = MMRSelector(settings=get_settings()).select([], 100)
    assert selection.selected_passages == []
    assert selection.mmr_scores == {}
    assert selection.redundancy_penalties == {}
    assert selection.total_tokens == 0


# ---------------------------------------------------------------------------
# Stage 7 — conditional extractive compression
# ---------------------------------------------------------------------------

_FOUR_WORD_SENTENCE = "alpha beta gamma delta."


def test_compression_not_triggered_within_budget():
    compressor = ExtractiveCompressor()
    passages = [
        _passage("p1", 0.9, token_count=30, text=_FOUR_WORD_SENTENCE),
        _passage("p2", 0.8, token_count=30, text=_FOUR_WORD_SENTENCE),
    ]
    result, compressed = compressor.compress(passages, QUERY, 100)

    assert result.was_compressed is False
    assert result.original_tokens == 60
    assert result.compressed_tokens == 60
    assert result.original_tokens == result.compressed_tokens
    assert result.compression_ratio == 1.0
    assert result.retained_sentences == []
    assert result.removed_sentences == []
    assert result.removed_count == 0
    # Pure pass-through: the very same objects come back.
    assert len(compressed) == 2
    assert compressed[0] is passages[0]
    assert compressed[1] is passages[1]


def test_compression_not_triggered_at_exact_budget():
    compressor = ExtractiveCompressor()
    passages = [
        _passage("p1", 0.9, token_count=10),
        _passage("p2", 0.8, token_count=10),
    ]
    result, compressed = compressor.compress(passages, QUERY, 20)

    assert result.was_compressed is False
    assert result.original_tokens == 20
    assert result.compressed_tokens == 20
    assert result.compression_ratio == 1.0
    assert compressed[0] is passages[0]


def test_compression_triggers_over_budget_and_is_extractive():
    compressor = ExtractiveCompressor()
    original_text = " ".join([_FOUR_WORD_SENTENCE] * 4)  # 4 sentences, 16 words
    passages = [
        _passage("p1", 0.9, token_count=40, text=original_text),
        _passage("p2", 0.8, token_count=40, text=original_text.replace("alpha", "omega")),
    ]
    result, compressed = compressor.compress(passages, QUERY, 20)

    assert result.was_compressed is True
    assert result.original_tokens == 80
    assert result.compressed_tokens <= 20
    assert result.compression_ratio < 1.0
    assert result.compression_ratio == pytest.approx(
        result.compressed_tokens / result.original_tokens
    )
    assert result.retained_sentences != []

    # Extractive proof: nothing new is ever written.
    combined_originals = " ".join(p.text for p in passages)
    for sentence in result.retained_sentences:
        assert sentence in combined_originals
    for removed in result.removed_sentences:
        assert removed in combined_originals
    for sentence in result.retained_sentences:
        assert sentence not in result.removed_sentences

    assert len(compressed) <= len(passages)
    for passage in compressed:
        pieces = _sentences(passage.text)
        assert pieces != []
        # Pure extractive output: every retained fragment is copied verbatim
        # from the originals (the budget safety net may truncate the tail of a
        # kept sentence, so a fragment must be a substring, not a whole one).
        for piece in pieces:
            assert piece in combined_originals
            for word in piece.split():
                assert word in combined_originals.split()
        assert passage.token_count == compressor.count_tokens(passage.text)


def test_compression_drops_passages_that_lose_every_sentence():
    compressor = ExtractiveCompressor()
    keep_text = " ".join(["alpha beta gamma delta."] * 3)
    drop_text = " ".join(["zeta beta gamma delta."] * 3)
    passages = [
        _passage("p1", 0.9, token_count=50, text=keep_text),
        _passage("p2", 0.8, token_count=50, text=drop_text),
    ]
    result, compressed = compressor.compress(passages, QUERY, 10)

    assert result.was_compressed is True
    assert [p.chunk_id for p in compressed] == ["p1"]
    assert result.removed_count == len(result.removed_sentences)
    assert result.removed_count > 0
    # Every sentence of the dropped passage is reported as removed...
    dropped_sentences = _sentences(passages[1].text)
    assert dropped_sentences != []
    for sentence in dropped_sentences:
        assert sentence in result.removed_sentences
    # ...and none of its text survives in the compressed output.
    assert all("zeta" not in passage.text for passage in compressed)


def test_compression_survives_hostile_unpunctuated_input():
    compressor = ExtractiveCompressor()
    hostile_text = " ".join("word{0}".format(i) for i in range(300))
    passages = [_passage("h1", 0.9, token_count=300, text=hostile_text)]

    result, compressed = compressor.compress(passages, QUERY, 25)

    assert result.was_compressed is True
    assert result.compressed_tokens <= 25
    assert len(compressed) == 1
    assert compressed[0].token_count <= 25


def test_compression_empty_input():
    compressor = ExtractiveCompressor()
    result, compressed = compressor.compress([], QUERY, 100)
    assert result.was_compressed is False
    assert result.original_tokens == 0
    assert result.compressed_tokens == 0
    assert result.compression_ratio == 1.0
    assert compressed == []


# ---------------------------------------------------------------------------
# Stage 8 — context assembly
# ---------------------------------------------------------------------------


def test_assembly_reorders_into_document_order():
    assembler = ContextAssembler()
    # Relevance order: (d2, 3), (d1, 0), (d1, 2), (d1, 1)
    passages = [
        _passage("d2-3", 0.95, token_count=5, text="fourth", doc_id="d2", position=3),
        _passage("d1-0", 0.90, token_count=5, text="first", doc_id="d1", position=0),
        _passage("d1-2", 0.85, token_count=5, text="third", doc_id="d1", position=2),
        _passage("d1-1", 0.80, token_count=5, text="second", doc_id="d1", position=1),
    ]
    context = assembler.assemble(passages, "Which one is first?", 100)

    assert [(p.doc_id, p.position) for p in context.passages] == [
        ("d1", 0),
        ("d1", 1),
        ("d1", 2),
        ("d2", 3),
    ]
    assert context.original_order == ["d1-0", "d1-1", "d1-2", "d2-3"]
    assert [p.original_order for p in context.passages] == [0, 1, 2, 3]
    assert context.total_tokens == 20
    assert context.query == "Which one is first?"
    assert context.budget_tokens == 100


def test_assembly_context_text_is_numbered_blocks():
    assembler = ContextAssembler()
    passages = [
        _passage("d1-0", 0.9, token_count=5, text="first", doc_id="d1", position=0),
        _passage("d1-1", 0.8, token_count=5, text="second", doc_id="d1", position=1),
    ]
    context = assembler.assemble(passages, "What is first?", 100)

    assert "[1] " in context.context_text
    assert "[2] " in context.context_text
    assert context.context_text.startswith("[1] first")
    assert "[2] second" in context.context_text
    assert "\n\n" in context.context_text
    assert context.query == "What is first?"

    prompt = assembler.build_prompt(context.context_text, context.query)
    assert context.context_text in prompt
    assert "What is first?" in prompt


def test_assembly_empty_passages():
    assembler = ContextAssembler()
    context = assembler.assemble([], "q", 100)
    assert context.context_text == ""
    assert context.total_tokens == 0
    assert context.passages == []
    assert context.original_order == []
    assert context.query == "q"

    # The prompt builder still produces a deterministic, non-empty prompt.
    prompt = assembler.build_prompt(context.context_text, context.query)
    assert prompt.strip() != ""
    assert "q" in prompt
