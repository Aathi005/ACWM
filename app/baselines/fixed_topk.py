"""
Baseline 1 — Fixed Top-k RAG.

Semantics (deliberately the simplest dense-RAG control)
------------------------------------------------------
* Retrieval: **dense only**, the top ``k`` hits straight from the shared
  :class:`~app.retrieval.vector_retriever.VectorRetriever`, i.e.
  ``pipeline.vector_retriever.search(pipeline.embedding_service.embed_query(q),
  top_k=k)`` with ``k = FIXED_TOPK = 5`` by default (overridable through a
  ``fixed_topk`` setting when present).
* No hybrid re-ranking, no MMR diversity selection, no adaptive context budget.
* No compression.
* The retained passages are put back into original document order (via
  ``ContextAssembler``) before prompting, so the only difference from ACWM is
  the retrieval/selection strategy itself.

``retrieved_ids`` is the dense ranking (highest cosine similarity first) and is
what ``Recall@5`` is computed from. Chunks missing from ``chunks_lookup`` are
dropped. Failures inside retrieval/embedding degrade to an empty context rather
than raising.

Python 3.9.6: no PEP 604 unions, no lowercase builtin generics.
"""

from typing import Any, Dict, List, Mapping, Optional

from app.baselines.base import (
    BaseBaseline,
    BaselineResult,
    elapsed_ms,
    generate_answer,
    new_timer,
    passage_from_chunk,
)

__all__ = ["FixedTopKBaseline", "FIXED_TOPK"]

#: Fixed number of dense passages every query receives.
FIXED_TOPK = 5


def resolve_top_k(settings: Any) -> int:
    """``settings.fixed_topk`` when it is a positive int, else ``FIXED_TOPK``."""
    raw = getattr(settings, "fixed_topk", None)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return FIXED_TOPK
    return value if value > 0 else FIXED_TOPK


class FixedTopKBaseline(BaseBaseline):
    """Dense top-k retrieval with document-order assembly, no compression."""

    name = "fixed_topk"

    def run(
        self,
        query: str,
        chunks_lookup: Mapping[str, Any],
        skip_generation: bool = False,
    ) -> BaselineResult:
        started = new_timer()
        top_k = resolve_top_k(self.settings)
        lookup = chunks_lookup or {}
        pipeline = self.pipeline

        hits: List[Any] = []
        retrieval_error: Optional[str] = None
        try:
            query_embedding = pipeline.embedding_service.embed_query(str(query or ""))
            hits = list(pipeline.vector_retriever.search(query_embedding, top_k=top_k))
        except Exception as exc:  # noqa: BLE001 - an empty context beats a crash
            hits = []
            # Never echo raw exception text into API metadata (redaction).
            retrieval_error = type(exc).__name__

        retrieved_ids: List[str] = []
        retrieved_scores: Dict[str, float] = {}
        passages: List[Any] = []
        for chunk_id, score in hits:
            cid = str(chunk_id)
            if cid in retrieved_scores:
                continue
            chunk = lookup.get(cid)
            if chunk is None:
                continue
            value = float(score)
            retrieved_ids.append(cid)
            retrieved_scores[cid] = value
            passages.append(
                passage_from_chunk(
                    chunk, semantic_sim=value, hybrid_score=value
                )
            )

        assembled = self.assemble(passages, query, 0)
        answer = generate_answer(pipeline, assembled, query, skip_generation)
        latency = elapsed_ms(started)

        metadata: Dict[str, Any] = {
            "top_k": int(top_k),
            "dense_hits": len(hits),
            "retained_passages": len(passages),
            "strategy": "dense_topk",
        }
        if retrieval_error:
            metadata["retrieval_error"] = retrieval_error

        return self.make_result(
            method=self.name,
            query=query,
            assembled=assembled,
            retrieved_ids=retrieved_ids,
            retrieved_scores=retrieved_scores,
            answer=answer,
            latency_ms=latency,
            extra_metadata=metadata,
        )
