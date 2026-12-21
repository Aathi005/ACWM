"""
Stage 3 — over-provisioned candidate retrieval.

Merges semantic hits (``VectorRetriever`` over ``FAISSVectorStore``) with
BM25 lexical hits (``LexicalRetriever``) into a single candidate pool of at
most ``CANDIDATE_POOL_SIZE`` (default 20) passages, i.e. the ACWM paper's
``k >> B(q)`` over-provisioned pool that later stages filter.

Algorithm
---------
1. Over-sample both retrievers with ``max(pool*3, pool)`` results, capped by
   each index size, so the merged union can still reach ``pool``.
2. Merge by ``chunk_id``. Each source's raw scores are min-max normalised into
   ``[0, 1]``; a constant-score source maps every present id to ``1.0`` and
   every absent id to ``0.0`` (so ties stay ties instead of being blown up).
3. Drop ids that are absent from ``chunks_lookup`` (``Chunk`` objects and
   plain dicts are both accepted).
4. Sort deterministically by
   ``(-(semantic_score + lexical_score), -semantic_score, chunk_id)`` and
   truncate to ``candidate_pool_size``.

An empty index or empty lookup returns ``[]``; nothing here raises.

Strict Python 3.9.6: ``Optional``/``Dict``/``List``/``Mapping``/``Any`` from
``typing``; no PEP 604 unions; no lowercase builtin generics.
"""

import logging
from typing import Any, Dict, List, Mapping, Optional, Tuple

from pydantic import BaseModel

logger = logging.getLogger("acwm.retrieval.candidate")

__all__ = ["CandidatePassage", "CandidateRetriever"]


class CandidatePassage(BaseModel):
    """A retrieved candidate passage with metadata and normalised scores."""

    chunk_id: str
    text: str
    doc_id: str
    doc_filename: str
    page_num: Optional[int] = None
    position: int = 0
    token_count: int = 0
    semantic_score: float = 0.0
    lexical_score: float = 0.0


def _min_max(scores: Dict[str, float]) -> Dict[str, float]:
    """Min-max normalise to ``[0, 1]``; constant sets map present ids to 1.0."""
    if not scores:
        return {}
    values = list(scores.values())
    lo = min(values)
    hi = max(values)
    if hi - lo <= 1e-12:
        return {cid: 1.0 for cid in scores}
    span = hi - lo
    return {cid: float((value - lo) / span) for cid, value in scores.items()}


def _lookup_field(chunk: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a ``Chunk``-like object or dict."""
    value = getattr(chunk, name, None)
    if value is not None:
        return value
    if isinstance(chunk, Mapping):
        return chunk.get(name, default)
    return default


class CandidateRetriever:
    """Retrieve an over-provisioned candidate pool from semantic + lexical search."""

    def __init__(
        self,
        embedding_service: Any,
        vector_retriever: Any,
        lexical_retriever: Any,
        candidate_pool_size: int = 20,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_retriever = vector_retriever
        self.lexical_retriever = lexical_retriever
        self.candidate_pool_size = int(candidate_pool_size)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _index_size(retriever: Any) -> int:
        try:
            return int(getattr(retriever, "index_size", 0) or 0)
        except (TypeError, ValueError):
            return 0

    def _fetch_k(self, retriever: Any, over_sample: int) -> int:
        """Cap the request at the index size; empty index -> 0.

        A duck-typed retriever that does not expose ``index_size`` is queried
        optimistically instead of being silently disabled.
        """
        if not hasattr(retriever, "index_size"):
            return over_sample
        size = self._index_size(retriever)
        if size <= 0:
            return 0
        return min(over_sample, size)

    def _semantic_hits(self, query: str, k: int) -> List[Tuple[str, float]]:
        if k <= 0:
            return []
        query_emb = self.embedding_service.embed_query(query)
        return [
            (str(cid), float(score))
            for cid, score in self.vector_retriever.search(query_emb, top_k=k)
        ]

    def _lexical_hits(self, query: str, k: int) -> List[Tuple[str, float]]:
        if k <= 0:
            return []
        return [
            (str(cid), float(score))
            for cid, score in self.lexical_retriever.search(query, top_k=k)
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve_candidates(
        self,
        query: str,
        chunks_lookup: Mapping[str, Any],
        pool_size: Optional[int] = None,
    ) -> List[CandidatePassage]:
        """Return up to ``candidate_pool_size`` merged, normalised candidates.

        An explicit positive ``pool_size`` overrides the configured pool for
        this call only; ``self.candidate_pool_size`` is never mutated.
        """
        effective_pool = max(self.candidate_pool_size, 1)
        if pool_size is not None and not isinstance(pool_size, bool):
            try:
                requested = int(pool_size)
            except (TypeError, ValueError):
                requested = 0
            if requested >= 1:
                effective_pool = requested
        over_sample = max(effective_pool * 3, effective_pool)

        sem_results = self._semantic_hits(query, self._fetch_k(self.vector_retriever, over_sample))
        lex_results = self._lexical_hits(query, self._fetch_k(self.lexical_retriever, over_sample))

        raw_sem: Dict[str, float] = {}
        for cid, score in sem_results:
            previous = raw_sem.get(cid)
            if previous is None or score > previous:
                raw_sem[cid] = score
        raw_lex: Dict[str, float] = {}
        for cid, score in lex_results:
            previous = raw_lex.get(cid)
            if previous is None or score > previous:
                raw_lex[cid] = score

        sem_scores = _min_max(raw_sem)
        lex_scores = _min_max(raw_lex)

        lookup = chunks_lookup or {}
        candidates: List[CandidatePassage] = []
        for cid in set(sem_scores) | set(lex_scores):
            chunk = lookup.get(cid)
            if chunk is None:
                continue
            page = _lookup_field(chunk, "page_num", None)
            if page is None:
                page = _lookup_field(chunk, "page", None)
            candidates.append(
                CandidatePassage(
                    chunk_id=cid,
                    text=str(_lookup_field(chunk, "text", "") or ""),
                    doc_id=str(_lookup_field(chunk, "doc_id", "") or ""),
                    doc_filename=str(_lookup_field(chunk, "doc_filename", "") or ""),
                    page_num=None if page is None else int(page),
                    position=int(_lookup_field(chunk, "position", 0) or 0),
                    token_count=int(_lookup_field(chunk, "token_count", 0) or 0),
                    semantic_score=float(sem_scores.get(cid, 0.0)),
                    lexical_score=float(lex_scores.get(cid, 0.0)),
                )
            )

        candidates.sort(
            key=lambda c: (
                -(c.semantic_score + c.lexical_score),
                -c.semantic_score,
                c.chunk_id,
            )
        )
        result = candidates[:effective_pool]

        logger.info(
            "Candidate retrieval: %d semantic + %d lexical -> %d merged -> %d kept "
            "(pool=%d, over_sample=%d)",
            len(sem_results),
            len(lex_results),
            len(candidates),
            len(result),
            effective_pool,
            over_sample,
        )
        return result
