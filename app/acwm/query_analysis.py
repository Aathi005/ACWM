"""
Stage 1 — query analysis / classification.

Deterministic, rule-based classifier that maps a natural-language query onto
one of the five locked ACWM ``QueryType`` members. No model, no randomness, no
network access: the same query always yields the same analysis.

Rule priority (highest specificity first)
-----------------------------------------
``multi-section`` > ``summarization`` > ``comparative`` > ``multi-hop`` >
``factual``.

Pattern tables (all matched case-insensitively)
-----------------------------------------------
multi-section::

    \\b(each|every)\\s+(section|chapter|part|subsection|appendix)\\b
    \\b(section|chapter)[- ]by[- ](section|chapter)\\b
    \\bper\\s+(section|chapter|part)\\b
    \\ball\\s+(the\\s+)?(sections|chapters|parts)\\b
    \\bfor\\s+each\\s+(section|chapter|part)\\b
    \\b(across|throughout)\\s+(all\\s+)?(the\\s+)?(sections|chapters|paper|document|documents)\\b
    \\blist\\b.*\\b(each|every|all)\\b

summarization::

    \\bsummari[sz](e|se|zed|sed|zation|sation)\\b
    \\bsummary\\b, \\bsum\\s+up\\b, \\btl;?dr\\b, \\boverview\\b
    \\bmain\\s+(findings|points|contributions|results|ideas)\\b
    \\bkey\\s+(findings|points|takeaways)\\b
    \\bin\\s+short\\b, \\bhigh[- ]level\\b
    \\bbriefly\\s+(describe|explain|summari[sz]e)\\b

comparative::

    \\bcompar(e|es|ed|ing|ison|isons|ative)\\b
    \\bcompared\\s+(to|with)\\b, \\bin\\s+comparison\\s+(to|with)\\b
    \\bversus\\b, \\bvs\\.?\\b
    \\bdifference(s)?\\s+(between|in)\\b
    \\b(better|worse|higher|lower|faster|slower|more|less)\\s+than\\b
    \\bcontrast\\b, \\bin\\s+contrast\\b, \\brelative\\s+to\\b, \\bin\\s+terms\\s+of\\b

multi-hop (chained reasoning over several passages)::

    >= 2 interrogatives (how|why|what|which|when|where|who|whom|whose)
    >= 2 question marks
    \\b(and|then)\\s+(how|why|which|what)\\b
    \\band\\s+then\\b, \\bafter\\s+which\\b, \\bfollowed\\s+by\\b
    \\bas\\s+well\\s+as\\b, \\bin\\s+turn\\b, \\bsubsequently\\b, \\bprior\\s+to\\b

factual (default fallback)::

    \\b(what|which|who|when|where|whom|whose)\\b
    \\bhow\\s+(many|much|long|often)\\b
    \\bdefine\\b, \\bwhat\\s+is\\b, \\bis\\s+(there|it)\\b, \\bdoes\\b, \\bdid\\b

Derived fields
--------------
``complexity_score`` (0..1) blends three deterministic signals::

    0.35 * min(1, n_words / 40)
  + 0.25 * min(1, n_clause_markers / 4)      # , ; ? and/or/but/then
  + 0.40 * TYPE_COMPLEXITY[query_type]       # factual 0.10 .. multi-section 0.80

``evidence_requirement`` is ``single passage`` for factual queries, ``multiple
passages`` for comparative/multi-hop/summarization queries and ``cross-document
synthesis`` for multi-section queries.

``estimated_passages`` is a type-dependent base (factual 2 … multi-section 8)
plus ``round(2 * complexity_score)``, capped at 20 (the default candidate pool).

``confidence`` (0..1) reflects the *matched-evidence margin* between the
winning type and the runner-up::

    0.50 + 0.45 * ((top - second) / top)      # clipped to [0.30, 0.99]

Empty/whitespace queries classify as ``factual`` with confidence 0.20 and never
raise.

Strict Python 3.9.6: ``Optional``/``Dict``/``List``/``Tuple`` from ``typing``;
no PEP 604 unions; no lowercase builtin generics.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple

from app.acwm.schemas import QueryAnalysis, QueryType
from app.utils.config import ACWMSettings, get_settings

logger = logging.getLogger("acwm.query_analysis")

__all__ = ["QueryAnalyzer", "PRIORITY"]

#: Highest-specificity-first evaluation order.
PRIORITY: Tuple[QueryType, ...] = (
    QueryType.MULTI_SECTION,
    QueryType.SUMMARIZATION,
    QueryType.COMPARATIVE,
    QueryType.MULTI_HOP,
    QueryType.FACTUAL,
)

_MULTI_SECTION_PATTERNS = [
    r"\b(each|every)\s+(section|chapter|part|subsection|appendix)\b",
    r"\b(section|chapter)[- ]by[- ](section|chapter)\b",
    r"\bper\s+(section|chapter|part)\b",
    r"\ball\s+(the\s+)?(sections|chapters|parts)\b",
    r"\bfor\s+each\s+(section|chapter|part)\b",
    r"\b(across|throughout)\s+(all\s+)?(the\s+)?(sections|chapters|paper|document|documents)\b",
    r"\blist\b.*\b(each|every|all)\b",
]

_SUMMARIZATION_PATTERNS = [
    r"\bsummari[sz](e|se|zed|sed|zation|sation)\b",
    r"\bsummary\b",
    r"\bsum\s+up\b",
    r"\btl;?dr\b",
    r"\boverview\b",
    r"\bmain\s+(findings|points|contributions|results|ideas)\b",
    r"\bkey\s+(findings|points|takeaways)\b",
    r"\bin\s+short\b",
    r"\bhigh[- ]level\b",
    r"\bbriefly\s+(describe|explain|summari[sz]e)\b",
]

_COMPARATIVE_PATTERNS = [
    r"\bcompar(e|es|ed|ing|ison|isons|ative)\b",
    r"\bcompared\s+(to|with)\b",
    r"\bin\s+comparison\s+(to|with)\b",
    r"\bversus\b",
    r"\bvs\.?\b",
    r"\bdifference(s)?\s+(between|in)\b",
    r"\b(better|worse|higher|lower|faster|slower|more|less)\s+than\b",
    r"\bcontrast\b",
    r"\brelative\s+to\b",
    r"\bin\s+terms\s+of\b",
]

_MULTI_HOP_CHAIN_PATTERNS = [
    r"\b(and|then)\s+(how|why|which|what)\b",
    r"\band\s+then\b",
    r"\bafter\s+which\b",
    r"\bfollowed\s+by\b",
    r"\bas\s+well\s+as\b",
    r"\bin\s+turn\b",
    r"\bsubsequently\b",
    r"\bprior\s+to\b",
]

_FACTUAL_PATTERNS = [
    r"\b(what|which|who|when|where|whom|whose)\b",
    r"\bhow\s+(many|much|long|often)\b",
    r"\bdefine\b",
    r"\bwhat\s+is\b",
    r"\bis\s+(there|it)\b",
    r"\bdoes\b",
    r"\bdid\b",
]

_INTERROGATIVE_RE = re.compile(
    r"\b(how|why|what|which|when|where|who|whom|whose)\b", re.IGNORECASE
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_CLAUSE_RE = re.compile(r"[,;?]|\b(and|or|but|then)\b", re.IGNORECASE)

_COMPILED: Dict[str, List["re.Pattern"]]
_COMPILED = {
    "multi_section": [re.compile(p, re.IGNORECASE) for p in _MULTI_SECTION_PATTERNS],
    "summarization": [re.compile(p, re.IGNORECASE) for p in _SUMMARIZATION_PATTERNS],
    "comparative": [re.compile(p, re.IGNORECASE) for p in _COMPARATIVE_PATTERNS],
    "multi_hop_chain": [re.compile(p, re.IGNORECASE) for p in _MULTI_HOP_CHAIN_PATTERNS],
    "factual": [re.compile(p, re.IGNORECASE) for p in _FACTUAL_PATTERNS],
}

#: Type-specific contribution to ``complexity_score``.
TYPE_COMPLEXITY: Dict[QueryType, float] = {
    QueryType.FACTUAL: 0.10,
    QueryType.COMPARATIVE: 0.55,
    QueryType.MULTI_HOP: 0.65,
    QueryType.SUMMARIZATION: 0.55,
    QueryType.MULTI_SECTION: 0.80,
}

#: Type-dependent base number of passages the answer is expected to need.
TYPE_BASE_PASSAGES: Dict[QueryType, int] = {
    QueryType.FACTUAL: 2,
    QueryType.COMPARATIVE: 4,
    QueryType.MULTI_HOP: 4,
    QueryType.SUMMARIZATION: 6,
    QueryType.MULTI_SECTION: 8,
}

EVIDENCE_REQUIREMENT: Dict[QueryType, str] = {
    QueryType.FACTUAL: "single passage",
    QueryType.COMPARATIVE: "multiple passages",
    QueryType.MULTI_HOP: "multiple passages",
    QueryType.SUMMARIZATION: "multiple passages",
    QueryType.MULTI_SECTION: "cross-document synthesis",
}

_MAX_ESTIMATED_PASSAGES = 20


def _count_any(patterns: List["re.Pattern"], text: str) -> int:
    """Total number of pattern matches (each pattern may match repeatedly)."""
    return sum(len(pattern.findall(text)) for pattern in patterns)


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class QueryAnalyzer:
    """Rule-based Stage-1 query classifier (deterministic, offline)."""

    def __init__(self, settings: Optional[ACWMSettings] = None) -> None:
        self.settings = settings if settings is not None else get_settings()

    # ------------------------------------------------------------------
    # Signal extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _signal_scores(query: str) -> Dict[QueryType, float]:
        """Raw per-type evidence counts for ``query``."""
        interrogatives = len(_INTERROGATIVE_RE.findall(query))
        chain_hits = _count_any(_COMPILED["multi_hop_chain"], query)
        multi_hop = float(max(0, interrogatives - 1) + chain_hits)
        if query.count("?") >= 2:
            multi_hop += 1.0
        return {
            QueryType.MULTI_SECTION: float(
                _count_any(_COMPILED["multi_section"], query)
            ),
            QueryType.SUMMARIZATION: float(
                _count_any(_COMPILED["summarization"], query)
            ),
            QueryType.COMPARATIVE: float(_count_any(_COMPILED["comparative"], query)),
            QueryType.MULTI_HOP: multi_hop,
            QueryType.FACTUAL: 1.0 if _count_any(_COMPILED["factual"], query) else 0.0,
        }

    @staticmethod
    def _classify(scores: Dict[QueryType, float]) -> QueryType:
        """Pick the highest-priority type with non-zero evidence."""
        for query_type in PRIORITY:
            if scores.get(query_type, 0.0) > 0.0:
                return query_type
        return QueryType.FACTUAL

    @staticmethod
    def _confidence(scores: Dict[QueryType, float]) -> float:
        """Margin-based confidence in the chosen classification."""
        ranked = sorted(scores.values(), reverse=True)
        top = ranked[0] if ranked else 0.0
        second = ranked[1] if len(ranked) > 1 else 0.0
        if top <= 0.0:
            # Default fallback with no supporting evidence.
            return 0.35
        margin = (top - second) / top
        return round(_clip(0.50 + 0.45 * margin, 0.30, 0.99), 4)

    @staticmethod
    def _complexity(query: str, query_type: QueryType) -> float:
        """Deterministic blend of length, clause markers and query type."""
        word_count = len(_WORD_RE.findall(query.lower()))
        length_factor = min(1.0, word_count / 40.0)
        clause_factor = min(1.0, len(_CLAUSE_RE.findall(query)) / 4.0)
        type_factor = TYPE_COMPLEXITY.get(query_type, 0.10)
        blended = 0.35 * length_factor + 0.25 * clause_factor + 0.40 * type_factor
        return round(_clip(blended, 0.0, 1.0), 4)

    @staticmethod
    def _estimated_passages(query_type: QueryType, complexity: float) -> int:
        base = TYPE_BASE_PASSAGES.get(query_type, 2)
        estimate = base + int(round(2.0 * complexity))
        return int(_clip(estimate, 1, _MAX_ESTIMATED_PASSAGES))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, query: str) -> QueryAnalysis:
        """Classify ``query`` and derive all ``QueryAnalysis`` fields."""
        text = query if isinstance(query, str) else ("" if query is None else str(query))
        text = text.strip()

        if not text:
            logger.debug("Empty query -> factual (low confidence).")
            return QueryAnalysis(
                query_type=QueryType.FACTUAL,
                complexity_score=0.0,
                evidence_requirement=EVIDENCE_REQUIREMENT[QueryType.FACTUAL],
                estimated_passages=1,
                confidence=0.20,
            )

        scores = self._signal_scores(text)
        query_type = self._classify(scores)
        confidence = self._confidence(scores)
        complexity = self._complexity(text, query_type)
        estimated = self._estimated_passages(query_type, complexity)

        logger.debug(
            "Query analysis: type=%s complexity=%.4f estimated_passages=%d "
            "confidence=%.4f signals=%s",
            query_type.value,
            complexity,
            estimated,
            confidence,
            {k.value: v for k, v in scores.items()},
        )
        return QueryAnalysis(
            query_type=query_type,
            complexity_score=complexity,
            evidence_requirement=EVIDENCE_REQUIREMENT[query_type],
            estimated_passages=estimated,
            confidence=confidence,
        )
