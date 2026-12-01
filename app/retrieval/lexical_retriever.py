"""
BM25 lexical retrieval.

Uses ``rank_bm25`` when available, otherwise falls back to a simple
TF-IDF approximation.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Dict, List, Tuple

logger = logging.getLogger("acwm.retrieval.lexical")


def _tokenize(text: str) -> List[str]:
    """Lowercase whitespace+punctuation tokenizer."""
    return re.findall(r"[a-z0-9]+", text.lower())


class LexicalRetriever:
    """BM25-based keyword retrieval over chunked passages."""

    def __init__(self) -> None:
        self._bm25 = None
        self._chunk_ids: List[str] = []
        self._corpus_tokens: List[List[str]] = []
        self._use_rank_bm25 = False

    def build_index(self, chunks: List[Dict]) -> None:
        """Build a BM25 index from a list of dicts with 'chunk_id' and 'text'."""
        self._chunk_ids = [c["chunk_id"] for c in chunks]
        self._corpus_tokens = [_tokenize(c["text"]) for c in chunks]

        try:
            from rank_bm25 import BM25Okapi  # type: ignore
            self._bm25 = BM25Okapi(self._corpus_tokens)
            self._use_rank_bm25 = True
            logger.info("BM25 index built (rank_bm25) with %d documents.", len(chunks))
        except ImportError:
            self._use_rank_bm25 = False
            logger.warning("rank_bm25 not installed; using TF-IDF fallback.")
            self._build_tfidf_fallback()

    def search(self, query: str, top_k: int = 20) -> List[Tuple[str, float]]:
        """Return (chunk_id, bm25_score) pairs, highest first."""
        if not self._chunk_ids:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return [(cid, 0.0) for cid in self._chunk_ids[:top_k]]

        if self._use_rank_bm25 and self._bm25 is not None:
            scores = self._bm25.get_scores(query_tokens)
            top_indices = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
            return [(self._chunk_ids[i], float(scores[i])) for i in top_indices]

        return self._tfidf_search(query_tokens, top_k)

    # ── TF-IDF fallback ───────────────────────────────────────────

    def _build_tfidf_fallback(self) -> None:
        self._df: Counter = Counter()
        self._tf: List[Counter] = []
        self._doc_lens: List[int] = []
        for tokens in self._corpus_tokens:
            tf = Counter(tokens)
            self._tf.append(tf)
            self._doc_lens.append(len(tokens))
            for term in set(tokens):
                self._df[term] += 1
        n = len(self._corpus_tokens)
        self._idf: Dict[str, float] = {}
        for term, df in self._df.items():
            self._idf[term] = math.log((n - df + 0.5) / (df + 0.5) + 1)
        self._avg_dl = sum(self._doc_lens) / max(n, 1)

    def _tfidf_search(self, query_tokens: List[str], top_k: int) -> List[Tuple[str, float]]:
        k1, b = 1.5, 0.75
        scores = []
        for i, tf in enumerate(self._tf):
            dl = self._doc_lens[i]
            score = 0.0
            for qt in query_tokens:
                if qt in tf:
                    freq = tf[qt]
                    idf = self._idf.get(qt, 0.0)
                    numer = freq * (k1 + 1)
                    denom = freq + k1 * (1 - b + b * dl / self._avg_dl)
                    score += idf * numer / denom
            scores.append(score)
        top_indices = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
        return [(self._chunk_ids[i], scores[i]) for i in top_indices]

    @property
    def index_size(self) -> int:
        return len(self._chunk_ids)
