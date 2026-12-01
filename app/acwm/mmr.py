"""
Stages 5-6 — diversity-aware selection (MMR) and the budget check.

Implements the paper's maximal-marginal-relevance rule over the Stage-4 ranked
candidates::

    M(p) = S(p, q) - lambda * max_{p' in C} Sim(p, p')

where

* ``S(p, q)``            = ``ScoredPassage.hybrid_score`` (Stage 4); it is
  **not** recomputed here,
* ``Sim(p, p')``         = cosine similarity read from the Phase-2 vector store
  (``FAISSVectorStore.pairwise_similarity`` via ``VectorRetriever.store``); the
  stored L2-normalised vectors are reused, so **no embedding model is ever
  called** in this stage,
* ``C``                  = the set already selected this round,
* ``lambda``             = ``MMR_LAMBDA`` (default ``0.5``, paper value), read
  from an explicit argument, then ``settings.mmr_lambda``, then the default.

Algorithm (Stages 5-6, greedy, deterministic)
----------------------------------------------
1. Start with ``C = []`` and the candidate list in Stage-4 order.
2. For every remaining passage compute ``max_sim`` against the *current* ``C``
   (recomputed each round, never cached), then ``M(p)``.
3. Pick the highest ``M(p)``. Ties break on ``hybrid_score`` descending, then
   ``chunk_id`` ascending, so runs are reproducible.
4. Append to ``C``, add its token count (``ScoredPassage.token_count``; falls
   back to ``token_counter.count_tokens(text)`` when it is ``<= 0``), and stop
   **immediately** once ``total_tokens >= budget_tokens``. A boundary passage
   that pushes the total over the budget is still kept — Stage 7 is the stage
   that enforces the budget (conditional extractive compression).

Documented conventions / limitations
------------------------------------
* ``selection_rank`` is **1-based** (1 = first passage chosen).
* ``mmr_score`` = ``M(p)`` and ``redundancy_penalty`` = ``lambda * max_sim`` are
  stamped onto each selected ``ScoredPassage`` and mirrored in the
  ``mmr_scores`` / ``redundancy_penalties`` dicts keyed by ``chunk_id``.
* Similarity is clamped to ``[0, 1]`` (the paper's ``Sim`` is a non-negative
  cosine): a negative cosine would otherwise act as a *bonus* instead of a
  redundancy penalty. Vectors are L2-normalised upstream, so the clamp only
  affects anti-correlated passages.
* ``Sim`` degrades to ``0.0`` (i.e. no penalty) when no vector store is
  supplied, when a passage id is not indexed, or when the lookup raises. This
  stage never raises because of a similarity failure.
* Duplicate ``chunk_id`` values in the input are collapsed to their first
  (highest-ranked) occurrence so the ``chunk_id``-keyed score dicts stay
  one-to-one with the selected passages.

Strict Python 3.9.6: ``Optional``/``Any``/``Dict``/``List``/``Tuple`` from
``typing``; no PEP 604 unions; no lowercase builtin generics.
"""

import logging
import math
from typing import Any, Dict, List, Optional

from app.acwm.schemas import ScoredPassage, SelectionResult
from app.utils.config import ACWMSettings, get_settings
from app.utils.token_counter import get_token_counter

logger = logging.getLogger("acwm.mmr")

__all__ = ["MMRSelector", "DEFAULT_MMR_LAMBDA"]

DEFAULT_MMR_LAMBDA = 0.5

#: Sentinel meaning "the token-counter factory already failed; use the local
#: word-based estimate from now on".
_COUNTER_UNAVAILABLE = object()

_counter_cache: Any = None


def _get_counter() -> Optional[Any]:
    """Return a cached :class:`TokenCounter`, or ``None`` if unavailable."""
    global _counter_cache  # noqa: PLW0603 - process-wide lazy singleton
    if _counter_cache is None:
        try:
            _counter_cache = get_token_counter()
        except Exception as exc:  # noqa: BLE001 - optional dependency
            logger.debug("Token counter unavailable (%s); using word estimate.", exc)
            _counter_cache = _COUNTER_UNAVAILABLE
    if _counter_cache is _COUNTER_UNAVAILABLE:
        return None
    return _counter_cache


def _word_estimate(text: str) -> int:
    """Local fallback: 1 token ~= 0.75 words (identical to the project fallback)."""
    words = (text or "").split()
    if not words:
        return 0
    return max(1, int(len(words) * 1.33 + 0.5))


def _count_tokens(text: str) -> int:
    """Token count for ``text`` via the project counter, with a local fallback."""
    counter = _get_counter()
    if counter is not None:
        try:
            return max(0, int(counter.count_tokens(text)))
        except Exception:  # noqa: BLE001 - never let counting break selection
            pass
    return _word_estimate(text)


def _passage_tokens(passage: ScoredPassage) -> int:
    """``ScoredPassage.token_count`` when positive, else counted from ``text``."""
    try:
        tokens = int(getattr(passage, "token_count", 0) or 0)
    except (TypeError, ValueError):
        tokens = 0
    if tokens > 0:
        return tokens
    return _count_tokens(str(getattr(passage, "text", "") or ""))


def _hybrid(passage: ScoredPassage) -> float:
    """``S(p, q)`` for ``passage`` (``None``/bad values degrade to ``0.0``)."""
    try:
        value = float(getattr(passage, "hybrid_score", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def _similarity_getter(vector_store: Any) -> Optional[Any]:
    """Bound ``pairwise_similarity`` callable exposed by ``vector_store``."""
    if vector_store is None:
        return None
    getter = getattr(vector_store, "pairwise_similarity", None)
    if callable(getter):
        return getter
    # Accept a ``VectorRetriever``-like wrapper that hides the store.
    store = getattr(vector_store, "store", None)
    getter = getattr(store, "pairwise_similarity", None)
    if callable(getter):
        return getter
    return None


def _safe_similarity(getter: Optional[Any], a: str, b: str) -> float:
    """Cosine similarity in ``[0, 1]``; ``0.0`` when it cannot be resolved."""
    if getter is None:
        return 0.0
    try:
        value = float(getter(str(a), str(b)))
    except Exception:  # noqa: BLE001 - unknown id / store failure -> no penalty
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _stamp_selection(
    passage: ScoredPassage, mmr_score: float, penalty: float, rank: int
) -> ScoredPassage:
    """Write the selection metadata onto ``passage`` (copy on frozen models)."""
    updates = {
        "mmr_score": float(mmr_score),
        "redundancy_penalty": float(penalty),
        "selection_rank": int(rank),
    }
    try:
        for name, value in updates.items():
            setattr(passage, name, value)
        return passage
    except Exception:  # noqa: BLE001 - immutable model -> work on a copy
        copier = getattr(passage, "model_copy", None)
        if callable(copier):
            try:
                return copier(update=updates)
            except Exception:  # noqa: BLE001
                pass
        return passage


class MMRSelector:
    """Greedy MMR selection with an early stop at the Stage-2 token budget."""

    def __init__(
        self,
        lambda_param: Optional[float] = None,
        settings: Optional[ACWMSettings] = None,
    ) -> None:
        self.settings = settings if settings is not None else get_settings()
        if lambda_param is not None:
            raw = lambda_param
        else:
            raw = getattr(self.settings, "mmr_lambda", DEFAULT_MMR_LAMBDA)
        try:
            resolved = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "lambda_param must be a float in [0, 1], got {0!r}".format(raw)
            ) from exc
        if not math.isfinite(resolved) or resolved < 0.0 or resolved > 1.0:
            raise ValueError(
                "lambda_param must be within [0, 1], got {0!r}".format(resolved)
            )
        self.lambda_param = resolved

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select(
        self,
        scored_passages: List[ScoredPassage],
        budget_tokens: int,
        vector_store: Optional[Any] = None,
    ) -> SelectionResult:
        """Run Stages 5-6 and return the selected passages plus score dicts."""
        try:
            budget = int(budget_tokens)
        except (TypeError, ValueError):
            budget = 0
        budget = max(0, budget)

        candidates = self._dedupe(scored_passages)
        if not candidates:
            logger.debug("MMR selection: no candidates for budget %d.", budget)
            return SelectionResult(
                selected_passages=[],
                mmr_scores={},
                redundancy_penalties={},
                total_tokens=0,
                budget_tokens=budget,
            )

        getter = _similarity_getter(vector_store)
        remaining: List[ScoredPassage] = list(candidates)
        selected: List[ScoredPassage] = []
        mmr_scores: Dict[str, float] = {}
        penalties: Dict[str, float] = {}
        total_tokens = 0

        while remaining:
            best_index = -1
            best_key = None
            best_mmr = 0.0
            best_penalty = 0.0

            for index, candidate in enumerate(remaining):
                max_sim = 0.0
                for chosen in selected:
                    sim = _safe_similarity(getter, candidate.chunk_id, chosen.chunk_id)
                    if sim > max_sim:
                        max_sim = sim
                penalty = self.lambda_param * max_sim
                mmr = _hybrid(candidate) - penalty
                key = (-mmr, -_hybrid(candidate), str(candidate.chunk_id))
                if best_key is None or key < best_key:
                    best_key = key
                    best_index = index
                    best_mmr = mmr
                    best_penalty = penalty

            if best_index < 0:  # pragma: no cover - defensive
                break

            chosen_passage = remaining.pop(best_index)
            rank = len(selected) + 1
            chosen_passage = _stamp_selection(
                chosen_passage, best_mmr, best_penalty, rank
            )
            selected.append(chosen_passage)
            mmr_scores[str(chosen_passage.chunk_id)] = float(best_mmr)
            penalties[str(chosen_passage.chunk_id)] = float(best_penalty)
            total_tokens += _passage_tokens(chosen_passage)

            if total_tokens >= budget:
                break

        logger.info(
            "MMR selection: %d/%d passage(s) selected, %d token(s) vs budget %d "
            "(lambda=%.2f, similarities=%s)",
            len(selected),
            len(candidates),
            total_tokens,
            budget,
            self.lambda_param,
            "on" if getter is not None else "off",
        )

        return SelectionResult(
            selected_passages=selected,
            mmr_scores=mmr_scores,
            redundancy_penalties=penalties,
            total_tokens=int(total_tokens),
            budget_tokens=int(budget),
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _dedupe(scored_passages: Optional[List[ScoredPassage]]) -> List[ScoredPassage]:
        """Collapse repeated ``chunk_id`` values, keeping the first occurrence."""
        unique: List[ScoredPassage] = []
        seen: Dict[str, int] = {}
        for passage in scored_passages or []:
            chunk_id = str(getattr(passage, "chunk_id", "") or "")
            if chunk_id in seen:
                logger.debug("MMR selection: dropping duplicate chunk_id '%s'.", chunk_id)
                continue
            seen[chunk_id] = len(unique)
            unique.append(passage)
        return unique
