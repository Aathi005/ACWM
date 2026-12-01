"""
Stage 8 — context assembly.

The paper reorders the retained passages back into **original document order**
before prompting, so the LLM reads evidence in the order the authors wrote it
(even though selection happened in relevance/MMR order).

Ordering key: ``(doc_id, position, chunk_id)`` — stable and deterministic, with
``chunk_id`` breaking ties between chunks that share a document position.
``ScoredPassage.original_order`` is stamped with the **0-based** index in that
reordered sequence, and duplicate ids are broken by their incoming order so the
sort is fully stable.

``context_text`` is one numbered block per passage joined by a blank line::

    [1] first passage text

    [2] second passage text

``AssembledContext.original_order`` lists the ``chunk_id`` values in assembled
order; ``total_tokens`` sums the passage token counts (falling back to a count
over ``text`` when a passage reports ``0``).

``build_prompt`` returns a deterministic, provider-agnostic prompt containing
the context and the question; the LLM is instructed to answer only from the
supplied context. No network, no model and no randomness is involved here.

Strict Python 3.9.6: ``Optional``/``Any``/``List`` from ``typing``; no PEP 604
unions; no lowercase builtin generics.
"""

import logging
from typing import Any, List, Optional

from app.acwm.schemas import AssembledContext, ScoredPassage
from app.utils.token_counter import get_token_counter

logger = logging.getLogger("acwm.assembly")

__all__ = ["ContextAssembler", "PROMPT_TEMPLATE"]

PROMPT_TEMPLATE = (
    "You are a careful research assistant. Answer the question using ONLY the "
    "numbered context passages supplied below. If the context does not contain "
    "the answer, reply that the context is insufficient; do not use outside "
    "knowledge and do not invent citations. Cite passage numbers such as [1] "
    "when you use their content.\n"
    "\n"
    "CONTEXT:\n"
    "{context}\n"
    "\n"
    "QUESTION: {query}\n"
    "\n"
    "ANSWER:"
)

_EMPTY_CONTEXT = "(no context passages were retained)"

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
    """Local fallback counter: 1 token ~= 0.75 words."""
    words = (text or "").split()
    if not words:
        return 0
    return max(1, int(len(words) * 1.33 + 0.5))


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class ContextAssembler:
    """Deterministic document-order context assembly and prompt building."""

    def __init__(self, token_counter: Optional[Any] = None) -> None:
        self._token_counter = token_counter

    # ------------------------------------------------------------------
    # Token helpers
    # ------------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        """Token count for ``text`` (project counter, local fallback)."""
        counter = self._token_counter if self._token_counter is not None else _get_counter()
        if counter is not None:
            try:
                return max(0, int(counter.count_tokens(text)))
            except Exception:  # noqa: BLE001 - never break assembly
                pass
        return _word_estimate(text)

    def _passage_tokens(self, passage: Any) -> int:
        tokens = _safe_int(getattr(passage, "token_count", 0))
        if tokens > 0:
            return tokens
        return self.count_tokens(str(getattr(passage, "text", "") or ""))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assemble(
        self,
        passages: List[ScoredPassage],
        query: str,
        budget_tokens: int,
    ) -> AssembledContext:
        """Reorder ``passages`` into document order and build the context text."""
        items: List[Any] = [p for p in (passages or [])]
        query_text = query if isinstance(query, str) else ("" if query is None else str(query))
        budget = max(0, _safe_int(budget_tokens))

        if not items:
            return AssembledContext(
                context_text="",
                total_tokens=0,
                passages=[],
                original_order=[],
                query=query_text,
                budget_tokens=budget,
            )

        ordered = sorted(
            enumerate(items),
            key=lambda pair: (
                str(getattr(pair[1], "doc_id", "") or ""),
                _safe_int(getattr(pair[1], "position", 0)),
                str(getattr(pair[1], "chunk_id", "") or ""),
                pair[0],
            ),
        )

        ordered_passages: List[Any] = []
        for index, (_incoming, passage) in enumerate(ordered):
            ordered_passages.append(self._stamp_order(passage, index))

        blocks: List[str] = []
        total_tokens = 0
        for index, passage in enumerate(ordered_passages, start=1):
            blocks.append("[{0}] {1}".format(index, str(getattr(passage, "text", "") or "")))
            total_tokens += self._passage_tokens(passage)

        context_text = "\n\n".join(blocks)
        logger.debug(
            "Context assembly: %d passage(s), %d token(s), budget %d.",
            len(ordered_passages),
            total_tokens,
            budget,
        )

        return AssembledContext(
            context_text=context_text,
            total_tokens=int(total_tokens),
            passages=ordered_passages,
            original_order=[
                str(getattr(p, "chunk_id", "") or "") for p in ordered_passages
            ],
            query=query_text,
            budget_tokens=budget,
        )

    def build_prompt(self, context_text: str, query: str) -> str:
        """Deterministic prompt combining ``context_text`` and ``query``."""
        context = str(context_text or "").strip() or _EMPTY_CONTEXT
        question = str(query or "").strip() or "(no question provided)"
        return PROMPT_TEMPLATE.format(context=context, query=question)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _stamp_order(passage: Any, index: int) -> Any:
        """Write ``original_order`` onto ``passage`` (copy on immutable models)."""
        try:
            setattr(passage, "original_order", int(index))
            return passage
        except Exception:  # noqa: BLE001 - immutable model -> work on a copy
            copier = getattr(passage, "model_copy", None)
            if callable(copier):
                try:
                    return copier(update={"original_order": int(index)})
                except Exception:  # noqa: BLE001
                    pass
            return passage
