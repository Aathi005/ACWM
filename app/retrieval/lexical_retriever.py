"""
BM25 lexical retrieval over chunked passages.

Uses ``rank_bm25.BM25Okapi`` (installed) as the primary scorer; a small
BM25-style TF-IDF approximation is kept **only** as an ``ImportError``
fallback so the pipeline still works on machines without ``rank_bm25``.

``build_index`` accepts both ``app.ingestion.chunker.Chunk`` objects and plain
dicts (``{"chunk_id": ..., "text": ...}``), so Phase-2 ingestion output and
lightweight dict fixtures are both supported. Field access goes through
``getattr`` first and ``[...]`` second; missing fields degrade to ``""``.

Tokenisation is unchanged from Phase 1: lowercase alphanumeric runs
(``[a-z0-9]+``), which drops punctuation and keeps numbers.

Ranking is deterministic: score descending, ties broken by ``chunk_id``
ascending so repeated runs and test assertions are stable. An empty corpus
(``build_index([])``) never raises: ``index_size`` is ``0`` and ``search``
returns ``[]``.

Strict Python 3.9.6: ``Optional``/``List``/``Tuple``/``Any``/``Dict`` from
``typing``; no PEP 604 unions; no lowercase builtin generics.
"""

import logging
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("acwm.retrieval.lexical")

__all__ = ["LexicalRetriever", "tokenize"]


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer (unchanged Phase-1 semantics)."""
    return re.findall(r"[a-z0-9]+", text.lower())


# Backwards-compatible private alias used by older call sites.
_tokenize = tokenize


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a ``Chunk``-like object, falling back to ``[name]``."""
    value = getattr(obj, name, None)
    if value is not None:
        return value
    if isinstance(obj, dict):
        return obj.get(name, default)
    try:
        return obj[name]
    except (KeyError, TypeError, IndexError):
        return default


class LexicalRetriever:
    """BM25 keyword retrieval over chunked passages."""

    def __init__(self) -> None:
        self._bm25: Optional[Any] = None
        self._chunk_ids: List[str] = []
        self._corpus_tokens: List[List[str]] = []
        self._use_rank_bm25 = False
        # TF-IDF fallback state
        self._tf: List[Counter] = []
        self._doc_lens: List[int] = []
        self._idf: Dict[str, float] = {}
        self._avg_dl: float = 0.0

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def build_index(self, chunks: List[Any]) -> None:
        """Build the BM25 index from ``Chunk`` objects or ``dict`` records."""
        chunk_list = list(chunks or [])
        self._chunk_ids = [str(_field(c, "chunk_id", "")) for c in chunk_list]
        self._corpus_tokens = [
            tokenize(str(_field(c, "text", "") or "")) for c in chunk_list
        ]
        self._bm25 = None
        self._use_rank_bm25 = False

        if not chunk_list:
            self._use_rank_bm25 = False
            self._build_tfidf_fallback()
            logger.info("BM25 index built with 0 documents (empty corpus).")
            return

        total_tokens = sum(len(tokens) for tokens in self._corpus_tokens)
        if total_tokens == 0:
            # BM25Okapi divides by the average document length; all-empty
            # documents would make it 0. Treat as a degenerate lexical index.
            self._build_tfidf_fallback()
            logger.warning(
                "Lexical index has %d document(s) but no tokens; "
                "all lexical scores will be 0.0.",
                len(chunk_list),
            )
            return

        try:
            from rank_bm25 import BM25Okapi  # type: ignore

            self._bm25 = BM25Okapi(self._corpus_tokens)
            self._use_rank_bm25 = True
            logger.info(
                "BM25 index built (rank_bm25) with %d documents.", len(chunk_list)
            )
        except ImportError:
            self._use_rank_bm25 = False
            logger.warning("rank_bm25 not installed; using TF-IDF fallback.")
            self._build_tfidf_fallback()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 20) -> List[Tuple[str, float]]:
        """Return ``(chunk_id, score)`` pairs, highest score first."""
        if not self._chunk_ids or top_k is None or int(top_k) <= 0:
            return []
        k = int(top_k)

        query_tokens = tokenize(query or "")
        if not query_tokens:
            # No lexical signal: deterministic identity ordering, score 0.0.
            ordered = sorted(self._chunk_ids)[:k]
            return [(cid, 0.0) for cid in ordered]

        if self._use_rank_bm25 and self._bm25 is not None:
            scores = [float(s) for s in self._bm25.get_scores(query_tokens)]
            pairs = list(zip(self._chunk_ids, scores))
        else:
            pairs = self._tfidf_scores(query_tokens)

        return self._rank(pairs, k)

    @staticmethod
    def _rank(pairs: List[Tuple[str, float]], top_k: int) -> List[Tuple[str, float]]:
        """Sort by score desc, then chunk_id asc; truncate to ``top_k``."""
        ordered = sorted(pairs, key=lambda item: (-item[1], item[0]))
        return [(cid, float(score)) for cid, score in ordered[:top_k]]

    # ------------------------------------------------------------------
    # TF-IDF fallback (ImportError only)
    # ------------------------------------------------------------------

    def _build_tfidf_fallback(self) -> None:
        self._tf = []
        self._doc_lens = []
        df: Counter = Counter()
        for tokens in self._corpus_tokens:
            tf = Counter(tokens)
            self._tf.append(tf)
            self._doc_lens.append(len(tokens))
            for term in set(tokens):
                df[term] += 1
        n = len(self._corpus_tokens)
        self._idf = {
            term: math.log((n - freq + 0.5) / (freq + 0.5) + 1)
            for term, freq in df.items()
        }
        self._avg_dl = (sum(self._doc_lens) / n) if n else 0.0

    def _tfidf_scores(self, query_tokens: List[str]) -> List[Tuple[str, float]]:
        k1, b = 1.5, 0.75
        avg_dl = self._avg_dl if self._avg_dl > 0 else 1.0
        pairs: List[Tuple[str, float]] = []
        for i, tf in enumerate(self._tf):
            dl = self._doc_lens[i]
            score = 0.0
            for qt in query_tokens:
                freq = tf.get(qt)
                if not freq:
                    continue
                idf = self._idf.get(qt, 0.0)
                numer = freq * (k1 + 1)
                denom = freq + k1 * (1 - b + b * dl / avg_dl)
                score += idf * numer / denom
            pairs.append((self._chunk_ids[i], float(score)))
        return pairs

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def index_size(self) -> int:
        """Number of indexed documents."""
        return len(self._chunk_ids)

    @property
    def chunk_ids(self) -> List[str]:
        """Indexed chunk ids in insertion order."""
        return list(self._chunk_ids)
