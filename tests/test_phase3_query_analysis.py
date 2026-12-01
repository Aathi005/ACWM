"""Phase 3 — Stage 1 (query analysis) and Stage 2 (adaptive budget) tests.

Deterministic, offline: the classifier and budget estimator are rule-based, so
every assertion here is an exact regression pin on the documented contract:

* the five canonical queries classify to their locked ``QueryType`` member and
  produce the measured adaptive budget,
* ``B(factual)`` is strictly smaller than every other query type's budget,
* every budget stays inside ``[B_min, B_max] == [256, 2048]``,
* repeated calls are byte-identical, and an empty query never raises.

Strict Python 3.9.6: ``from __future__ import annotations`` plus ``typing``
imports only; no ``X | Y`` and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import pytest

from app.acwm.budget import BudgetEstimator
from app.acwm.query_analysis import QueryAnalyzer
from app.acwm.schemas import QueryAnalysis, QueryType
from app.utils.config import get_settings

#: (query, expected type, measured budget) — the locked canonical table.
CANONICAL = [
    (
        "What dataset was used for evaluation?",
        QueryType.FACTUAL,
        298,
    ),
    (
        "How does ACWM compare to fixed top-k RAG in terms of token usage?",
        QueryType.COMPARATIVE,
        1065,
    ),
    (
        "Which component produces the candidate pool, and how does the scoring "
        "stage then influence faithfulness?",
        QueryType.MULTI_HOP,
        934,
    ),
    (
        "Summarize the main findings of the paper.",
        QueryType.SUMMARIZATION,
        1342,
    ),
    (
        "List the results reported in each section of the paper.",
        QueryType.MULTI_SECTION,
        1693,
    ),
]

CANONICAL_IDS = [case[1].value for case in CANONICAL]

#: One unambiguous extra phrasing per type (documented pattern hits only).
EXTRA_PHRASINGS = [
    ("What is the F1 score of ACWM?", QueryType.FACTUAL),
    ("Contrast ACWM with re-ranked retrieval.", QueryType.COMPARATIVE),
    (
        "Why does MMR reduce redundancy and how does compression interact with it?",
        QueryType.MULTI_HOP,
    ),
    ("Summarize the paper.", QueryType.SUMMARIZATION),
    ("For each section, report the obtained result.", QueryType.MULTI_SECTION),
]

ALL_QUERIES = [case[0] for case in CANONICAL] + [case[0] for case in EXTRA_PHRASINGS]


@pytest.fixture()
def analyzer() -> QueryAnalyzer:
    return QueryAnalyzer(get_settings())


@pytest.fixture()
def estimator() -> BudgetEstimator:
    return BudgetEstimator(get_settings())


# ---------------------------------------------------------------------------
# Stage 1 — classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("query,expected_type,expected_budget", CANONICAL, ids=CANONICAL_IDS)
def test_canonical_query_classification(
    analyzer: QueryAnalyzer,
    estimator: BudgetEstimator,
    query: str,
    expected_type: QueryType,
    expected_budget: int,
):
    analysis = analyzer.analyze(query)
    assert isinstance(analysis, QueryAnalysis)
    assert analysis.query_type is expected_type
    assert analysis.query_type.value == expected_type.value

    budget = estimator.estimate(analysis, query=query)
    assert budget.budget_tokens == expected_budget


@pytest.mark.parametrize("query", ALL_QUERIES)
def test_query_analysis_fields_are_valid(analyzer: QueryAnalyzer, query: str):
    analysis = analyzer.analyze(query)
    assert isinstance(analysis.query_type, QueryType)
    assert 0.0 <= analysis.complexity_score <= 1.0
    assert isinstance(analysis.complexity_score, float)
    assert analysis.estimated_passages >= 1
    assert isinstance(analysis.estimated_passages, int)
    assert 0.0 <= analysis.confidence <= 1.0
    assert isinstance(analysis.evidence_requirement, str)
    assert analysis.evidence_requirement.strip() != ""


@pytest.mark.parametrize("query,expected_type", EXTRA_PHRASINGS)
def test_extra_phrasings_hit_documented_patterns(
    analyzer: QueryAnalyzer, query: str, expected_type: QueryType
):
    assert analyzer.analyze(query).query_type is expected_type


# ---------------------------------------------------------------------------
# Stage 2 — adaptive budget
# ---------------------------------------------------------------------------


def test_factual_budget_is_strictly_smallest(
    analyzer: QueryAnalyzer, estimator: BudgetEstimator
):
    budgets = {}
    for query, query_type, _expected in CANONICAL:
        budgets[query_type] = estimator.estimate(
            analyzer.analyze(query), query=query
        ).budget_tokens

    factual = budgets[QueryType.FACTUAL]
    for other in (
        QueryType.COMPARATIVE,
        QueryType.MULTI_HOP,
        QueryType.SUMMARIZATION,
        QueryType.MULTI_SECTION,
    ):
        assert factual < budgets[other], (
            f"factual budget {factual} must be strictly below "
            f"{other.value} budget {budgets[other]}"
        )


@pytest.mark.parametrize("query,expected_type,expected_budget", CANONICAL, ids=CANONICAL_IDS)
def test_budget_bounds_and_settings_echo(
    analyzer: QueryAnalyzer,
    estimator: BudgetEstimator,
    query: str,
    expected_type: QueryType,
    expected_budget: int,
):
    settings = get_settings()
    estimate = estimator.estimate(analyzer.analyze(query), query=query)

    assert estimate.budget_tokens >= settings.budget_min_tokens
    assert estimate.budget_tokens <= settings.budget_max_tokens
    assert settings.budget_min_tokens == 256
    assert settings.budget_max_tokens == 2048
    assert estimate.budget_min == 256
    assert estimate.budget_max == 2048
    assert estimate.budget_min == settings.budget_min_tokens
    assert estimate.budget_max == settings.budget_max_tokens
    assert estimate.adjustment >= 0.0
    assert estimate.budget_tokens == pytest.approx(
        estimate.budget_min + estimate.adjustment, abs=0.5
    )


@pytest.mark.parametrize("query", ALL_QUERIES)
def test_budgets_stay_inside_bounds_for_every_query(
    analyzer: QueryAnalyzer, estimator: BudgetEstimator, query: str
):
    estimate = estimator.estimate(analyzer.analyze(query), query=query)
    assert 256 <= estimate.budget_tokens <= 2048


# ---------------------------------------------------------------------------
# Determinism / robustness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("query", ALL_QUERIES)
def test_analysis_and_budget_are_deterministic(
    analyzer: QueryAnalyzer, estimator: BudgetEstimator, query: str
):
    first_analysis = analyzer.analyze(query)
    second_analysis = analyzer.analyze(query)
    assert first_analysis.query_type is second_analysis.query_type
    assert first_analysis.complexity_score == second_analysis.complexity_score
    assert first_analysis.confidence == second_analysis.confidence
    assert first_analysis.estimated_passages == second_analysis.estimated_passages

    first_budget = estimator.estimate(first_analysis, query=query)
    second_budget = estimator.estimate(second_analysis, query=query)
    assert first_budget.budget_tokens == second_budget.budget_tokens
    assert first_budget.adjustment == second_budget.adjustment


def test_empty_query_is_valid_and_does_not_raise(
    analyzer: QueryAnalyzer, estimator: BudgetEstimator
):
    analysis = analyzer.analyze("")
    assert isinstance(analysis, QueryAnalysis)
    assert analysis.query_type is QueryType.FACTUAL
    assert 0.0 <= analysis.complexity_score <= 1.0
    assert analysis.estimated_passages >= 1
    assert 0.0 <= analysis.confidence <= 1.0
    assert analysis.evidence_requirement.strip() != ""

    estimate = estimator.estimate(analysis, query="")
    assert 256 <= estimate.budget_tokens <= 2048


def test_whitespace_only_query_behaves_like_empty(analyzer: QueryAnalyzer):
    analysis = analyzer.analyze("   \t\n  ")
    assert analysis.query_type is QueryType.FACTUAL
    assert 0.0 <= analysis.complexity_score <= 1.0
    assert 0.0 <= analysis.confidence <= 1.0
