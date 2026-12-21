"""
Baseline 5 — ACWM (the full 8-stage pipeline).

Semantics
---------
Delegates to the already-initialised pipeline::

    result = pipeline.run(query=query, chunks_lookup=chunks_lookup,
                          skip_generation=skip_generation)

and adapts the returned :class:`~app.acwm.schemas.PipelineResult` onto the
:class:`~app.baselines.base.BaselineResult` contract:

* ``passages``      = ``result.assembled_context.passages`` (already reordered
  into original document order by Stage 8),
* ``passage_ids``   = ``result.assembled_context.original_order`` (falling back
  to the per-passage ``chunk_id`` values if the two ever disagree),
* ``context_text``  = ``result.assembled_context.context_text``,
* ``context_tokens``= ``result.assembled_context.total_tokens``,
* ``answer``        = ``result.answer`` (the pipeline already honours
  ``skip_generation``),
* ``retrieved_ids`` = the **hybrid-ranked** ``result.scored_passages`` order
  (Stage 4), i.e. retrieval quality before document-order reordering. This is
  the documented choice for ``Recall@5``: MMR selection/compression can only
  remove passages, so scoring recall on the ranked pool does not punish the
  method for dropping redundant chunks,
* ``retrieved_scores`` = ``chunk_id -> hybrid_score`` for the same list.

Nothing here re-implements a stage; the adapter never mutates the pipeline and
never calls ``initialize_retrieval``.

Python 3.9.6: no PEP 604 unions, no lowercase builtin generics.
"""

from typing import Any, Dict, List, Mapping

from app.baselines.base import (
    BaseBaseline,
    BaselineResult,
    elapsed_ms,
    new_timer,
)

__all__ = ["ACWMBaseline"]


class ACWMBaseline(BaseBaseline):
    """Full ACWM 8-stage pipeline (the proposed method)."""

    name = "acwm"

    def run(
        self,
        query: str,
        chunks_lookup: Mapping[str, Any],
        skip_generation: bool = False,
    ) -> BaselineResult:
        started = new_timer()
        query_text = str(query or "")
        result = self.pipeline.run(
            query=query_text,
            chunks_lookup=chunks_lookup or {},
            skip_generation=skip_generation,
        )
        latency = elapsed_ms(started)

        assembled = getattr(result, "assembled_context", None)
        if assembled is None:  # pragma: no cover - pipeline always returns one
            assembled = self.assemble([], query_text, 0)

        scored_passages: List[Any] = list(getattr(result, "scored_passages", []) or [])
        retrieved_ids = [str(p.chunk_id) for p in scored_passages]
        retrieved_scores: Dict[str, float] = {
            str(p.chunk_id): float(getattr(p, "hybrid_score", 0.0) or 0.0)
            for p in scored_passages
        }

        metadata: Dict[str, Any] = {}
        pipeline_metadata = getattr(result, "metadata", None)
        if isinstance(pipeline_metadata, Mapping):
            metadata.update({str(k): v for k, v in pipeline_metadata.items()})

        timing = getattr(result, "timing", None)
        if isinstance(timing, Mapping):
            try:
                metadata["pipeline_timing_total_ms"] = float(
                    sum(float(v) for v in timing.values()) * 1000.0
                )
            except (TypeError, ValueError):
                pass

        metadata["strategy"] = "acwm_full_pipeline"
        metadata["retrieved_note"] = (
            "retrieved_ids = hybrid-ranked Stage-4 order (before document order)"
        )

        return self.make_result(
            method=self.name,
            query=query_text,
            assembled=assembled,
            retrieved_ids=retrieved_ids,
            retrieved_scores=retrieved_scores,
            answer=getattr(result, "answer", None),
            latency_ms=latency,
            extra_metadata=metadata,
        )
