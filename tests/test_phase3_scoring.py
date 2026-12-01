"""Phase 3 — Stage 4 (hybrid relevance ranking) tests.

Pins the paper's hybrid score::

    S(p, q) = alpha * Sim_sem(p, q) + beta * Lex(p, q) + gamma * Info(p, q)

with ``alpha + beta + gamma = 1``. All values are deterministic and offline:
``Sim_sem``/``Lex`` are injected on the candidate, ``Info`` is the documented
heuristic surrogate, and no embedding model or LLM is touched.

Strict Python 3.9.6: ``from __future__ import annotations`` plus ``typing``
imports only; no ``X | Y`` and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import pytest

from app.acwm.scoring import HybridScorer
from app.retrieval.candidate_retriever import CandidatePassage
from app.utils.config import get_settings

QUERY = "What dataset was used for evaluation?"

#: Same content-word count (4), different query coverage.
QUERY_MATCHING_TEXT = "the evaluation dataset was used for scoring"
UNRELATED_TEXT = "the baseline corpus was measured for latency"


def _candidate(
    chunk_id: str = "c1",
    text: str = QUERY_MATCHING_TEXT,
    semantic_score: float = 0.8,
    lexical_score: float = 0.6,
) -> CandidatePassage:
    return CandidatePassage(
        chunk_id=chunk_id,
        text=text,
        doc_id="doc-1",
        doc_filename="paper.pdf",
        page_num=3,
        position=7,
        token_count=42,
        semantic_score=semantic_score,
        lexical_score=lexical_score,
    )


# ---------------------------------------------------------------------------
# Weight validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "alpha,beta,gamma",
    [
        (0.5, 0.3, 0.3),  # sum > 1
        (0.4, 0.3, 0.2),  # sum < 1
        (0.0, 0.0, 0.0),  # degenerate
    ],
    ids=["sum-1.1", "sum-0.9", "sum-0.0"],
)
def test_validate_weights_rejects_bad_sums(alpha: float, beta: float, gamma: float):
    with pytest.raises(ValueError):
        HybridScorer.validate_weights(alpha, beta, gamma)
    with pytest.raises(ValueError):
        HybridScorer(alpha, beta, gamma)


@pytest.mark.parametrize(
    "alpha,beta,gamma",
    [
        (-0.1, 0.6, 0.5),  # negative, sums to 1
        (1.2, -0.1, -0.1),  # out of range, sums to 1
        (0.5, 0.5, 1.0),  # out of range, sums to 2
    ],
    ids=["negative", "above-one", "gamma-one"],
)
def test_validate_weights_rejects_out_of_range(
    alpha: float, beta: float, gamma: float
):
    with pytest.raises(ValueError):
        HybridScorer.validate_weights(alpha, beta, gamma)
    with pytest.raises(ValueError):
        HybridScorer(alpha, beta, gamma)


def test_constructor_accepts_paper_defaults():
    scorer = HybridScorer(0.5, 0.3, 0.2)
    assert scorer.alpha == pytest.approx(0.5)
    assert scorer.beta == pytest.approx(0.3)
    assert scorer.gamma == pytest.approx(0.2)

    from_settings = HybridScorer(settings=get_settings())
    assert from_settings.alpha == pytest.approx(0.5)
    assert from_settings.beta == pytest.approx(0.3)
    assert from_settings.gamma == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# score(): all three terms are really combined
# ---------------------------------------------------------------------------


def test_score_combines_all_three_terms():
    scorer = HybridScorer(0.5, 0.3, 0.2)
    candidate = _candidate(semantic_score=0.8, lexical_score=0.6)

    expected_info = HybridScorer.informativeness(candidate.text, QUERY)
    scored = scorer.score(candidate, QUERY)

    assert scored.chunk_id == "c1"
    assert scored.text == candidate.text
    assert scored.doc_id == "doc-1"
    assert scored.doc_filename == "paper.pdf"
    assert scored.page_num == 3
    assert scored.position == 7
    assert scored.token_count == 42

    # The three component fields are populated...
    assert scored.semantic_sim == pytest.approx(0.8)
    assert scored.lexical_rel == pytest.approx(0.6)
    assert scored.informativeness == pytest.approx(expected_info)
    assert 0.0 <= scored.informativeness <= 1.0

    # ...and combined with exactly the documented weights.
    assert scored.hybrid_score == pytest.approx(
        0.5 * 0.8 + 0.3 * 0.6 + 0.2 * expected_info
    )


def test_changing_weights_changes_the_score():
    candidate = _candidate(semantic_score=0.8, lexical_score=0.6)
    semantic_only = HybridScorer(1.0, 0.0, 0.0).score(candidate, QUERY)
    lexical_only = HybridScorer(0.0, 1.0, 0.0).score(candidate, QUERY)
    info_only = HybridScorer(0.0, 0.0, 1.0).score(candidate, QUERY)

    assert semantic_only.hybrid_score == pytest.approx(0.8)
    assert lexical_only.hybrid_score == pytest.approx(0.6)
    assert info_only.hybrid_score == pytest.approx(
        HybridScorer.informativeness(candidate.text, QUERY)
    )
    assert semantic_only.hybrid_score != lexical_only.hybrid_score


# ---------------------------------------------------------------------------
# Informativeness surrogate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        QUERY_MATCHING_TEXT,
        UNRELATED_TEXT,
        "",
        "dataset",
        "ACWM uses an adaptive budget. It compresses only when over budget.",
    ],
    ids=["matching", "unrelated", "empty", "single-term", "multi-sentence"],
)
def test_informativeness_stays_in_unit_range(text: str):
    value = HybridScorer.informativeness(text, QUERY)
    assert isinstance(value, float)
    assert 0.0 <= value <= 1.0


def test_informativeness_is_deterministic():
    first = HybridScorer.informativeness(QUERY_MATCHING_TEXT, QUERY)
    second = HybridScorer.informativeness(QUERY_MATCHING_TEXT, QUERY)
    assert first == second


def test_informativeness_prefers_query_terms_of_equal_length():
    matching = HybridScorer.informativeness(QUERY_MATCHING_TEXT, QUERY)
    unrelated = HybridScorer.informativeness(UNRELATED_TEXT, QUERY)
    assert matching > unrelated


# ---------------------------------------------------------------------------
# score_candidates(): ranking order
# ---------------------------------------------------------------------------


def test_score_candidates_sorted_by_hybrid_score_descending():
    scorer = HybridScorer(0.5, 0.3, 0.2)
    candidates = [
        _candidate("low", semantic_score=0.2, lexical_score=0.1),
        _candidate("high", semantic_score=0.9, lexical_score=0.8),
        _candidate("mid", semantic_score=0.5, lexical_score=0.5),
    ]
    scored = scorer.score_candidates(candidates, QUERY)

    assert [p.chunk_id for p in scored] == ["high", "mid", "low"]
    hybrid_scores = [p.hybrid_score for p in scored]
    assert hybrid_scores == sorted(hybrid_scores, reverse=True)


def test_score_candidates_ties_break_on_chunk_id():
    scorer = HybridScorer(0.5, 0.3, 0.2)
    candidates = [
        _candidate("b", semantic_score=0.5, lexical_score=0.5),
        _candidate("a", semantic_score=0.5, lexical_score=0.5),
    ]
    first = scorer.score_candidates(candidates, QUERY)
    second = scorer.score_candidates(candidates, QUERY)

    assert [p.chunk_id for p in first] == ["a", "b"]
    assert [p.hybrid_score for p in first] == pytest.approx(
        [p.hybrid_score for p in second]
    )
    assert first[0].hybrid_score == pytest.approx(first[1].hybrid_score)


def test_score_candidates_empty_list_returns_empty():
    assert HybridScorer(0.5, 0.3, 0.2).score_candidates([], QUERY) == []
