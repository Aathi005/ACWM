"""
Stage 2 — adaptive context budget.

Implements the paper's ``B(q) = B_min + f(q)`` subject to
``BUDGET_MIN_TOKENS`` (256) <= ``B(q)`` <= ``BUDGET_MAX_TOKENS`` (2048)::

    f(q)          = (B_max - B_min) * band_position
    band_position = lo + (hi - lo) * complexity_score

Each ``QueryType`` owns a **non-overlapping** band of ``band_position`` so the
budget ordering is strictly monotone for *any* complexity value:

===============  ==========
query type       band
===============  ==========
factual          [0.00, 0.15]
multi-hop        [0.25, 0.45]
comparative      [0.35, 0.60]
summarization    [0.55, 0.75]
multi-section    [0.70, 0.95]
===============  ==========

Because the factual band tops out at 0.15 while every other band starts at
0.25 or above, ``factual`` budgets are always *strictly* smaller than
comparative / multi-hop / summarization / multi-section budgets, and every
budget stays inside ``[B_min, B_max]``.

Settings are read from ``ACWMSettings`` (``budget_min_tokens`` /
``budget_max_tokens``, env aliases ``BUDGET_MIN_TOKENS`` / ``BUDGET_MAX_TOKENS``)
and are re-ordered defensively rather than raising if they are inverted.

Strict Python 3.9.6: ``Optional``/``Dict``/``Tuple`` from ``typing``; no
PEP 604 unions; no lowercase builtin generics.
"""

import logging
import math
from typing import Dict, Optional, Tuple

from app.acwm.schemas import BudgetEstimate, QueryAnalysis, QueryType
from app.utils.config import ACWMSettings, get_settings

logger = logging.getLogger("acwm.budget")

__all__ = ["BudgetEstimator", "BAND_POSITIONS", "DEFAULT_BUDGET_MIN", "DEFAULT_BUDGET_MAX"]

DEFAULT_BUDGET_MIN = 256
DEFAULT_BUDGET_MAX = 2048

#: Non-overlapping ``band_position`` ranges per query type.
BAND_POSITIONS: Dict[QueryType, Tuple[float, float]] = {
    QueryType.FACTUAL: (0.00, 0.15),
    QueryType.MULTI_HOP: (0.25, 0.45),
    QueryType.COMPARATIVE: (0.35, 0.60),
    QueryType.SUMMARIZATION: (0.55, 0.75),
    QueryType.MULTI_SECTION: (0.70, 0.95),
}


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _coerce_query_type(value: object) -> QueryType:
    """Interpret ``value`` as a ``QueryType``; unknown values -> factual."""
    if isinstance(value, QueryType):
        return value
    try:
        return QueryType(str(value))
    except (ValueError, TypeError):
        return QueryType.FACTUAL


class BudgetEstimator:
    """Adaptive token-budget calculator for ACWM Stage 2."""

    def __init__(self, settings: Optional[ACWMSettings] = None) -> None:
        self.settings = settings if settings is not None else get_settings()
        low = int(getattr(self.settings, "budget_min_tokens", DEFAULT_BUDGET_MIN))
        high = int(getattr(self.settings, "budget_max_tokens", DEFAULT_BUDGET_MAX))
        if low > high:
            logger.warning(
                "budget_min_tokens (%d) > budget_max_tokens (%d); swapping.", low, high
            )
            low, high = high, low
        self._budget_min = max(1, low)
        self._budget_max = max(self._budget_min, high)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def budget_min(self) -> int:
        """Configured ``B_min``."""
        return self._budget_min

    @property
    def budget_max(self) -> int:
        """Configured ``B_max``."""
        return self._budget_max

    # ------------------------------------------------------------------
    # Estimation
    # ------------------------------------------------------------------

    def estimate(
        self, query_analysis: QueryAnalysis, query: Optional[str] = None
    ) -> BudgetEstimate:
        """Return ``B(q) = B_min + f(q)`` for ``query_analysis``."""
        query_type = _coerce_query_type(
            getattr(query_analysis, "query_type", QueryType.FACTUAL)
        )
        raw_complexity = getattr(query_analysis, "complexity_score", 0.0)
        try:
            complexity = float(raw_complexity)
        except (TypeError, ValueError):
            complexity = 0.0
        if not math.isfinite(complexity):
            complexity = 0.0
        complexity = _clip(complexity, 0.0, 1.0)

        low_band, high_band = BAND_POSITIONS.get(
            query_type, BAND_POSITIONS[QueryType.FACTUAL]
        )
        band_position = low_band + (high_band - low_band) * complexity
        band_position = _clip(band_position, 0.0, 1.0)

        span = float(self._budget_max - self._budget_min)
        adjustment = span * band_position
        raw_budget = int(round(self._budget_min + adjustment))
        budget_tokens = int(_clip(raw_budget, self._budget_min, self._budget_max))

        reason = (
            f"{query_type.value} query: band [{low_band:.2f}, {high_band:.2f}] "
            f"at complexity {complexity:.4f} -> band position "
            f"{band_position:.4f} -> f(q)={adjustment:.1f} tokens added to "
            f"B_min={self._budget_min} (B_max={self._budget_max})"
        )
        logger.debug("Budget estimate: %d tokens (%s)", budget_tokens, reason)

        return BudgetEstimate(
            budget_tokens=budget_tokens,
            budget_min=self._budget_min,
            budget_max=self._budget_max,
            adjustment=float(adjustment),
            reason=reason,
        )
