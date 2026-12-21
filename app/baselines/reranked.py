"""
Baseline 3 — Re-ranked Retrieval.

Semantics
---------
* Stage 3-4 of ACWM only: the shared over-provisioned candidate pool
  (``pipeline.candidate_retriever.retrieve_candidates``) is re-ranked with the
  hybrid scorer (``pipeline.scorer.score_candidates``).
* The top ``FIXED_TOPK = 5`` passages by ``hybrid_score`` are kept, i.e. the
  same fixed count as the Fixed Top-k control.
* **No** MMR diversity selection, **no** adaptive context budget and **no**
  conditional compression.
* Kept passages are reordered into document order before prompting.

This isolates the contribution of hybrid relevance ranking: it differs from
``fixed_topk`` only in the ranking function, and from ``acwm`` in that it has
neither diversity selection, adaptive budgeting nor compression.

``retrieved_ids`` is the hybrid ranking (before document-order assembly).

Python 3.9.6: no PEP 604 unions, no lowercase builtin generics.
"""

from typing import Any, Dict, List, Mapping, Optional

from app.baselines.base import (
    BaseBaseline,
    BaselineResult,
    elapsed_ms,
    generate_answer,
    new_timer,
)

__all__ = ["RerankedBaseline", "FIXED_TOPK"]

#: Fixed number of re-ranked passages kept for the prompt.
FIXED_TOPK = 5


def resolve_top_k(settings: Any) -> int:
    """``settings.reranked_topk``/``settings.fixed_topk`` when positive, else 5."""
    for attribute in ("reranked_topk", "fixed_topk"):
        raw = getattr(settings, attribute, None)
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return FIXED_TOPK


class RerankedBaseline(BaseBaseline):
    """Over-provisioned candidates + hybrid ranking, top-k, no MMR/compression."""

    name = "reranked"

    def run(
        self,
        query: str,
        chunks_lookup: Mapping[str, Any],
        skip_generation: bool = False,
    ) -> BaselineResult:
        started = new_timer()
        lookup = chunks_lookup or {}
        top_k = resolve_top_k(self.settings)
        pipeline = self.pipeline

        candidates: List[Any] = []
        scored: List[Any] = []
        stage_error: Optional[str] = None
        try:
            candidates = list(
                pipeline.candidate_retriever.retrieve_candidates(str(query or ""), lookup)
            )
            scored = list(pipeline.scorer.score_candidates(candidates, str(query or "")))
        except Exception as exc:  # noqa: BLE001 - empty context beats a crash
            candidates = []
            scored = []
            # Never echo raw exception text into API metadata (redaction).
            stage_error = type(exc).__name__

        selected = scored[:top_k]
        retrieved_ids = [str(p.chunk_id) for p in selected]
        retrieved_scores = {
            str(p.chunk_id): float(getattr(p, "hybrid_score", 0.0) or 0.0)
            for p in selected
        }

        assembled = self.assemble(selected, query, 0)
        answer = generate_answer(pipeline, assembled, query, skip_generation)
        latency = elapsed_ms(started)

        metadata: Dict[str, Any] = {
            "strategy": "hybrid_rerank_topk",
            "top_k": int(top_k),
            "candidate_count": len(candidates),
            "ranked_count": len(scored),
            "retained_passages": len(selected),
            "candidate_pool_size": int(
                getattr(pipeline.candidate_retriever, "candidate_pool_size", 0) or 0
            ),
        }
        if stage_error:
            metadata["stage_error"] = stage_error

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
