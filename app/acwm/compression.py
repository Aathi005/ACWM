"""
Stage 7 — conditional extractive compression.

The paper only compresses **when the selected context exceeds the adaptive
budget** ``B(q)``::

    was_compressed = (sum(token_count(p) for p in selected) > B(q))

When the context already fits, this module is a pure pass-through: the very
same ``ScoredPassage`` objects are returned untouched (``was_compressed=False``,
``original_tokens == compressed_tokens``, ``compression_ratio == 1.0``).

Extractive algorithm (compression path)
---------------------------------------
1. Split every passage into sentences with ``re.split(r"(?<=[.!?])\\s+", text)``
   (whitespace after a terminal ``.``/``!``/``?``). No punctuation -> the whole
   passage is a single "sentence"; empty text -> no sentences.
2. Score each sentence by **query-term coverage**::

       coverage(s, q) = |unique content terms of q seen in s| / |unique content terms of q|

   where content terms are lowercase ``[a-z0-9]+`` tokens minus the fixed
   English stop-word list already used by Stage 4 (``app.acwm.scoring``
   ``STOPWORDS``). With no query content terms every sentence scores ``0.0``.
3. Greedily retain the highest-scoring sentences while the running token total
   stays ``<= budget_tokens``. Ties break on sentence position (earlier first),
   so the outcome is fully deterministic. Nothing is ever generated,
   paraphrased or reordered: retained sentences are re-joined **in original
   sentence order** per passage.
4. Rebuild each passage's ``text`` from its retained sentences and refresh
   ``token_count``; ``chunk_id``/``doc_id``/``doc_filename``/``page_num``/
   ``position``/scores are preserved (passages are copied, never mutated).
5. Passages that lose *every* sentence are dropped from the compressed list.
6. Safety net: if the retained set still exceeds ``budget_tokens`` (e.g. a
   single over-long sentence), the tail is truncated with
   ``TokenCounter.truncate_to_tokens`` and, if necessary, trailing passages are
   removed until ``compressed_tokens <= budget_tokens`` is guaranteed.

``CompressionResult.retained_sentences`` lists kept sentences in document order
(passage order, then sentence order) and ``removed_sentences`` holds the rest;
``removed_count == len(removed_sentences)``.

Robustness: empty input, ``None`` text, missing punctuation and single
sentences longer than the whole budget never raise.

Strict Python 3.9.6: ``Optional``/``Any``/``Dict``/``List``/``Tuple`` from
``typing``; no PEP 604 unions; no lowercase builtin generics.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.acwm.schemas import CompressionResult, ScoredPassage
from app.acwm.scoring import STOPWORDS
from app.utils.token_counter import get_token_counter

logger = logging.getLogger("acwm.compression")

__all__ = ["ExtractiveCompressor"]

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_TERM_RE = re.compile(r"[a-z0-9]+")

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


def _content_terms(text: str) -> List[str]:
    """Lowercase alphanumeric tokens minus the shared stop-word list."""
    return [t for t in _TERM_RE.findall((text or "").lower()) if t not in STOPWORDS]


def _coerce_tokens(value: Any) -> int:
    try:
        tokens = int(value or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, tokens)


def _text_of(passage: Any) -> str:
    return str(getattr(passage, "text", "") or "")


def _clone_passage(passage: Any, text: str, token_count: int) -> Any:
    """Copy ``passage`` with a new ``text``/``token_count`` (originals untouched)."""
    updates = {"text": text, "token_count": int(token_count)}
    copier = getattr(passage, "model_copy", None)
    if callable(copier):
        try:
            return copier(update=updates)
        except Exception:  # noqa: BLE001 - fall back to mutation-free dict copy
            pass
    if isinstance(passage, dict):
        clone = dict(passage)
        clone.update(updates)
        return clone
    import copy as _copy

    clone = _copy.copy(passage)
    for name, value in updates.items():
        try:
            setattr(clone, name, value)
        except Exception:  # noqa: BLE001 - best effort
            pass
    return clone


class ExtractiveCompressor:
    """Query-guided sentence-level extractive compression (Stage 7)."""

    def __init__(self, token_counter: Optional[Any] = None) -> None:
        self._token_counter = token_counter

    # ------------------------------------------------------------------
    # Token helpers
    # ------------------------------------------------------------------

    def _counter(self) -> Optional[Any]:
        if self._token_counter is not None:
            return self._token_counter
        return _get_counter()

    def count_tokens(self, text: str) -> int:
        """Token count for ``text`` (project counter, local fallback)."""
        counter = self._counter()
        if counter is not None:
            try:
                return max(0, int(counter.count_tokens(text)))
            except Exception:  # noqa: BLE001 - never break compression
                pass
        return _word_estimate(text)

    def truncate(self, text: str, max_tokens: int) -> str:
        """Truncate ``text`` to ``max_tokens`` tokens (project counter/fallback)."""
        limit = max(0, int(max_tokens))
        if limit <= 0 or not text:
            return ""
        counter = self._counter()
        if counter is not None:
            try:
                return str(counter.truncate_to_tokens(text, limit))
            except Exception:  # noqa: BLE001
                pass
        words = text.split()
        max_words = max(1, int(limit / 1.33))
        if len(words) <= max_words:
            return text
        return " ".join(words[:max_words])

    def _passage_tokens(self, passage: Any) -> int:
        tokens = _coerce_tokens(getattr(passage, "token_count", 0))
        if tokens > 0:
            return tokens
        return self.count_tokens(_text_of(passage))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compress(
        self,
        passages: List[ScoredPassage],
        query: str,
        budget_tokens: int,
    ) -> Tuple[CompressionResult, List[ScoredPassage]]:
        """Compress ``passages`` only when they exceed ``budget_tokens``."""
        items: List[Any] = [p for p in (passages or [])]
        try:
            budget = int(budget_tokens)
        except (TypeError, ValueError):
            budget = 0
        budget = max(0, budget)

        if not items:
            return (
                CompressionResult(
                    was_compressed=False,
                    original_tokens=0,
                    compressed_tokens=0,
                    compression_ratio=1.0,
                    retained_sentences=[],
                    removed_sentences=[],
                    removed_count=0,
                ),
                [],
            )

        original_tokens = sum(self._passage_tokens(p) for p in items)
        if original_tokens <= budget:
            logger.debug(
                "Compression skipped: %d token(s) <= budget %d.",
                original_tokens,
                budget,
            )
            return (
                CompressionResult(
                    was_compressed=False,
                    original_tokens=int(original_tokens),
                    compressed_tokens=int(original_tokens),
                    compression_ratio=1.0,
                    retained_sentences=[],
                    removed_sentences=[],
                    removed_count=0,
                ),
                items,
            )

        sentences_by_passage = self._split_passages(items)
        ranked = self._rank_sentences(sentences_by_passage, query)
        kept = self._greedy_keep(ranked, budget)

        compressed, retained, removed = self._rebuild(
            items, sentences_by_passage, kept
        )
        compressed, compressed_tokens = self._enforce_budget(compressed, budget)

        if compressed_tokens > 0 or original_tokens > 0:
            ratio = float(compressed_tokens) / float(original_tokens)
        else:  # pragma: no cover - original_tokens > budget >= 0 for this path
            ratio = 1.0

        logger.info(
            "Compression: %d -> %d token(s) (budget %d, %.1f%% removed, "
            "%d sentence(s) kept, %d removed).",
            original_tokens,
            compressed_tokens,
            budget,
            (1.0 - ratio) * 100.0,
            len(retained),
            len(removed),
        )

        return (
            CompressionResult(
                was_compressed=True,
                original_tokens=int(original_tokens),
                compressed_tokens=int(compressed_tokens),
                compression_ratio=float(ratio),
                retained_sentences=retained,
                removed_sentences=removed,
                removed_count=len(removed),
            ),
            compressed,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _split_passages(passages: Sequence[Any]) -> List[List[str]]:
        """Split each passage into non-empty stripped sentences."""
        split: List[List[str]] = []
        for passage in passages:
            text = _text_of(passage)
            if not text.strip():
                split.append([])
                continue
            pieces = [piece.strip() for piece in _SENTENCE_RE.split(text)]
            split.append([piece for piece in pieces if piece])
        return split

    @staticmethod
    def _rank_sentences(
        sentences_by_passage: Sequence[Sequence[str]], query: str
    ) -> List[Tuple[int, int, float, str]]:
        """Order sentences by query coverage, then document position.

        Returns ``(passage_index, sentence_index, coverage, text)`` tuples sorted
        best-first with a deterministic positional tie-break.
        """
        query_terms = set(_content_terms(query))
        scored: List[Tuple[int, int, float, str]] = []
        for p_index, sentences in enumerate(sentences_by_passage):
            for s_index, sentence in enumerate(sentences):
                if query_terms:
                    overlap = query_terms & set(_content_terms(sentence))
                    coverage = float(len(overlap)) / float(len(query_terms))
                else:
                    coverage = 0.0
                scored.append((p_index, s_index, coverage, sentence))
        scored.sort(key=lambda item: (-item[2], item[0], item[1]))
        return scored

    def _greedy_keep(
        self, ranked: Sequence[Tuple[int, int, float, str]], budget: int
    ) -> List[Tuple[int, int]]:
        """Greedily keep best sentences while the running total stays in budget."""
        kept: List[Tuple[int, int]] = []
        running = 0
        for p_index, s_index, _coverage, sentence in ranked:
            tokens = self.count_tokens(sentence)
            if running + tokens <= budget:
                kept.append((p_index, s_index))
                running += tokens
        if not kept and ranked and budget > 0:
            # Every sentence is longer than the budget: keep the best one,
            # truncated by the safety pass in ``_enforce_budget``.
            best = ranked[0]
            kept.append((best[0], best[1]))
            logger.debug(
                "Compression: no sentence fits budget %d; keeping best one "
                "truncated (%d token(s)).",
                budget,
                self.count_tokens(best[3]),
            )
        return kept

    def _rebuild(
        self,
        passages: Sequence[Any],
        sentences_by_passage: Sequence[Sequence[str]],
        kept: Sequence[Tuple[int, int]],
    ) -> Tuple[List[Any], List[str], List[str]]:
        """Rebuild passages from retained sentences in original order."""
        kept_by_passage: Dict[int, Dict[int, str]] = {}
        for p_index, s_index in kept:
            if 0 <= p_index < len(sentences_by_passage):
                sentences = sentences_by_passage[p_index]
                if 0 <= s_index < len(sentences):
                    kept_by_passage.setdefault(p_index, {})[s_index] = sentences[s_index]

        compressed: List[Any] = []
        retained: List[str] = []
        removed: List[str] = []

        for p_index, passage in enumerate(passages):
            sentences = sentences_by_passage[p_index]
            keep_map = kept_by_passage.get(p_index, {})
            kept_texts: List[str] = []
            for s_index, sentence in enumerate(sentences):
                if s_index in keep_map:
                    kept_texts.append(sentence)
                    retained.append(sentence)
                else:
                    removed.append(sentence)
            if not kept_texts:
                # Passages that lose every sentence carry no evidence.
                continue
            new_text = " ".join(kept_texts)
            compressed.append(_clone_passage(passage, new_text, self.count_tokens(new_text)))

        return compressed, retained, removed

    def _tokens_of(self, passages: Sequence[Any]) -> int:
        return sum(self._passage_tokens(p) for p in passages)

    def _enforce_budget(
        self, compressed: List[Any], budget: int
    ) -> Tuple[List[Any], int]:
        """Hard guarantee: ``sum(token_count) <= budget`` after this call."""
        total = self._tokens_of(compressed)
        if total <= budget or not compressed:
            return compressed, int(total)

        # 1) Truncate the tail passage to remove the overflow.
        overflow = total - budget
        last = compressed[-1]
        last_tokens = self._passage_tokens(last)
        keep = max(0, last_tokens - overflow)
        truncated_text = self.truncate(_text_of(last), keep)
        truncated_tokens = self.count_tokens(truncated_text) if truncated_text else 0
        compressed[-1] = _clone_passage(last, truncated_text, truncated_tokens)
        total = self._tokens_of(compressed)

        # 2) Drop trailing passages until the budget is met.
        while total > budget and len(compressed) > 1:
            dropped = compressed.pop()
            logger.debug(
                "Compression safety: dropping passage '%s' to respect budget.",
                getattr(dropped, "chunk_id", "?"),
            )
            total = self._tokens_of(compressed)

        # 3) Last resort: truncate the single remaining passage.
        if total > budget and compressed:
            only = compressed[0]
            truncated_text = self.truncate(_text_of(only), budget)
            truncated_tokens = self.count_tokens(truncated_text) if truncated_text else 0
            compressed[0] = _clone_passage(only, truncated_text, truncated_tokens)
            total = self._tokens_of(compressed)

        if total > budget:  # pragma: no cover - defensive, unreachable in practice
            logger.warning(
                "Compression could not reach budget %d (kept %d token(s)).",
                budget,
                total,
            )
        return compressed, int(total)
