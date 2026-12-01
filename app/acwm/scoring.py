"""
Stage 4 — hybrid relevance ranking.

Implements the paper's hybrid relevance score::

    S(p, q) = alpha * Sim_sem(p, q) + beta * Lex(p, q) + gamma * Info(p, q)

with ``alpha + beta + gamma = 1`` (paper defaults 0.5 / 0.3 / 0.2, overridable
through ``ACWMSettings.alpha/beta/gamma`` or the ``ALPHA``/``BETA``/``GAMMA``
env aliases).

``Sim_sem`` and ``Lex`` are *inputs*: ``CandidatePassage.semantic_score`` and
``CandidatePassage.lexical_score`` are already min-max normalised to ``[0, 1]``
by Stage 3, so this module does not re-normalise them (values outside
``[0, 1]`` are clamped defensively and logged).

``Info(p, q)`` — informativeness proxy
--------------------------------------
The paper does not specify an executable estimator for ``Info(p, q)``, so this
module uses a documented, deterministic **heuristic surrogate**::

    Info(p, q) = 0.7 * query_term_coverage(p, q) + 0.3 * length_factor(p)

    query_term_coverage = |unique query content terms in p| / |unique query content terms|
    length_factor       = min(1, log1p(token_proxy(p)) / log1p(512))

where content terms are lowercase ``[a-z0-9]+`` tokens minus a fixed English
stop-word list, and ``token_proxy`` is the number of such tokens (a proxy for
the paper's 512-token chunk size). It rewards passages that actually contain
the query's content words and are long enough to carry evidence, without any
model call, randomness, or network access.

**Scientific integrity:** this is a surrogate, *not* the paper's original
``Info(p, q)`` model. Results must be reported as an approximation of the
informativeness term, not as a reproduction of it.

Strict Python 3.9.6: ``Optional``/``Any``/``List``/``Dict``/``Set`` from
``typing``; no PEP 604 unions; no lowercase builtin generics.
"""

import logging
import math
import re
from typing import Any, Dict, List, Optional, Set

from app.acwm.schemas import ScoredPassage
from app.utils.config import ACWMSettings, get_settings

logger = logging.getLogger("acwm.scoring")

__all__ = ["HybridScorer", "DEFAULT_ALPHA", "DEFAULT_BETA", "DEFAULT_GAMMA", "STOPWORDS"]

DEFAULT_ALPHA = 0.5
DEFAULT_BETA = 0.3
DEFAULT_GAMMA = 0.2

_WEIGHT_TOLERANCE = 1e-6
_LENGTH_REFERENCE_TOKENS = 512.0

_TOKEN_RE = re.compile(r"[a-z0-9]+")

#: Fixed stop-word set removed before computing query-term coverage.
STOPWORDS: Set[str] = frozenset(
    """
    a about above after again against all also am an and any are aren't as at be
    because been before being below between both but by can cannot could couldn't
    did didn't do does doesn't doing don't down during each few for from further
    had hadn't has hasn't have haven't having he her here hers herself him himself
    his how i if in into is isn't it its itself just let's me more most mustn't my
    myself no nor not of off on once only or other ought our ours ourselves out
    over own same shan't she should shouldn't so some such than that the their
    theirs them themselves then there these they this those through to too under
    until up very was wasn't we were weren't what when where which while who whom
    why with won't would wouldn't you your yours yourself yourselves
    """.split()
)


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an object (attribute) or a mapping."""
    value = getattr(obj, name, None)
    if value is not None:
        return value
    if isinstance(obj, dict):
        return obj.get(name, default)
    return default


def _content_terms(text: str) -> List[str]:
    """Lowercase alphanumeric tokens minus stop-words (order preserved)."""
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in STOPWORDS]


class HybridScorer:
    """Weighted combination of semantic, lexical and informativeness signals."""

    def __init__(
        self,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        gamma: Optional[float] = None,
        settings: Optional[ACWMSettings] = None,
    ) -> None:
        self.settings = settings if settings is not None else get_settings()
        resolved_alpha = (
            float(alpha)
            if alpha is not None
            else float(getattr(self.settings, "alpha", DEFAULT_ALPHA))
        )
        resolved_beta = (
            float(beta)
            if beta is not None
            else float(getattr(self.settings, "beta", DEFAULT_BETA))
        )
        resolved_gamma = (
            float(gamma)
            if gamma is not None
            else float(getattr(self.settings, "gamma", DEFAULT_GAMMA))
        )
        self.validate_weights(resolved_alpha, resolved_beta, resolved_gamma)
        self.alpha = resolved_alpha
        self.beta = resolved_beta
        self.gamma = resolved_gamma

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def validate_weights(alpha: float, beta: float, gamma: float) -> None:
        """Raise ``ValueError`` unless weights are in ``[0, 1]`` and sum to 1."""
        try:
            values = [float(alpha), float(beta), float(gamma)]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"weights must be numeric, got alpha={alpha!r}, beta={beta!r}, "
                f"gamma={gamma!r}"
            ) from exc
        for name, value in zip(("alpha", "beta", "gamma"), values):
            if not math.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be within [0, 1], got {value}")
        total = sum(values)
        if abs(total - 1.0) > _WEIGHT_TOLERANCE:
            raise ValueError(
                f"weights must sum to 1.0: alpha({values[0]}) + beta({values[1]}) "
                f"+ gamma({values[2]}) = {total}"
            )

    # ------------------------------------------------------------------
    # Informativeness proxy
    # ------------------------------------------------------------------

    @staticmethod
    def informativeness(text: str, query: str) -> float:
        """Heuristic surrogate for ``Info(p, q)`` in ``[0, 1]`` (deterministic).

        ``0.7 * query-term coverage + 0.3 * log-length factor``; see the module
        docstring for the exact definition and its limitations.
        """
        passage_terms = _content_terms(text)
        query_terms = _content_terms(query)
        if query_terms:
            unique_query = set(query_terms)
            coverage = len(unique_query & set(passage_terms)) / float(len(unique_query))
        else:
            coverage = 0.0
        length_factor = min(
            1.0,
            math.log1p(float(len(passage_terms))) / math.log1p(_LENGTH_REFERENCE_TOKENS),
        )
        return _clip(0.7 * coverage + 0.3 * length_factor, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score(self, candidate: Any, query: str) -> ScoredPassage:
        """Score one candidate, returning a populated ``ScoredPassage``."""
        chunk_id = str(_field(candidate, "chunk_id", ""))
        text = str(_field(candidate, "text", "") or "")
        page = _field(candidate, "page_num", None)

        semantic_sim = float(_field(candidate, "semantic_score", 0.0) or 0.0)
        lexical_rel = float(_field(candidate, "lexical_score", 0.0) or 0.0)
        if not 0.0 <= semantic_sim <= 1.0:
            logger.debug(
                "chunk %s semantic_score %.6f outside [0, 1]; clamping",
                chunk_id,
                semantic_sim,
            )
            semantic_sim = _clip(semantic_sim, 0.0, 1.0)
        if not 0.0 <= lexical_rel <= 1.0:
            logger.debug(
                "chunk %s lexical_score %.6f outside [0, 1]; clamping",
                chunk_id,
                lexical_rel,
            )
            lexical_rel = _clip(lexical_rel, 0.0, 1.0)

        info = self.informativeness(text, query)
        hybrid = (
            self.alpha * semantic_sim + self.beta * lexical_rel + self.gamma * info
        )

        return ScoredPassage(
            chunk_id=chunk_id,
            text=text,
            doc_id=str(_field(candidate, "doc_id", "") or ""),
            doc_filename=str(_field(candidate, "doc_filename", "") or ""),
            page_num=None if page is None else int(page),
            position=int(_field(candidate, "position", 0) or 0),
            token_count=int(_field(candidate, "token_count", 0) or 0),
            semantic_sim=float(semantic_sim),
            lexical_rel=float(lexical_rel),
            informativeness=float(info),
            hybrid_score=float(hybrid),
        )

    def score_candidates(self, candidates: List[Any], query: str) -> List[ScoredPassage]:
        """Score and rank candidates: ``hybrid_score`` desc, then id asc."""
        scored = [self.score(candidate, query) for candidate in candidates or []]
        scored.sort(key=lambda p: (-p.hybrid_score, -p.semantic_sim, p.chunk_id))
        logger.debug(
            "Hybrid scoring: %d candidate(s) ranked (alpha=%.2f, beta=%.2f, gamma=%.2f)",
            len(scored),
            self.alpha,
            self.beta,
            self.gamma,
        )
        return scored
