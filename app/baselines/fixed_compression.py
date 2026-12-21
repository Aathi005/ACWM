"""
Baseline 4 — Fixed-Context Compression.

Semantics
---------
* Candidate pool + hybrid ranking exactly as in the re-ranked baseline.
* Keep the top ``FIXED_COMPRESSION_TOP_K = 10`` passages by ``hybrid_score``.
* Compress them with the shared extractive compressor using a **fixed** budget
  of ``FIXED_COMPRESSION_BUDGET_TOKENS = 512`` tokens:
  ``pipeline.compressor.compress(passages, query, 512)``.
* The budget is *fixed*, **not** the paper's adaptive ``B(q)`` — that is the
  only intended difference from ACWM's Stage 7 besides the missing MMR stage.
* No MMR diversity selection and no adaptive context budget.
* Compressed passages are reordered into document order before prompting.

``retrieved_ids`` is the hybrid ranking of the top-10 passages **before**
compression, so ``Recall@5`` reflects retrieval quality and is not distorted by
sentences dropped during compression.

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

__all__ = [
    "FixedCompressionBaseline",
    "FIXED_COMPRESSION_TOP_K",
    "FIXED_COMPRESSION_BUDGET_TOKENS",
]

#: Fixed number of hybrid-ranked passages fed to the compressor.
FIXED_COMPRESSION_TOP_K = 10

#: Fixed compression budget in tokens (NOT the adaptive B(q)).
FIXED_COMPRESSION_BUDGET_TOKENS = 512


class FixedCompressionBaseline(BaseBaseline):
    """Hybrid top-10 + extractive compression at a fixed 512-token budget."""

    name = "fixed_compression"

    def run(
        self,
        query: str,
        chunks_lookup: Mapping[str, Any],
        skip_generation: bool = False,
    ) -> BaselineResult:
        started = new_timer()
        lookup = chunks_lookup or {}
        pipeline = self.pipeline
        query_text = str(query or "")

        candidates: List[Any] = []
        scored: List[Any] = []
        stage_error: Optional[str] = None
        try:
            candidates = list(
                pipeline.candidate_retriever.retrieve_candidates(query_text, lookup)
            )
            scored = list(pipeline.scorer.score_candidates(candidates, query_text))
        except Exception as exc:  # noqa: BLE001 - empty context beats a crash
            candidates = []
            scored = []
            # Never echo raw exception text into API metadata (redaction).
            stage_error = type(exc).__name__

        ranked = scored[:FIXED_COMPRESSION_TOP_K]
        retrieved_ids = [str(p.chunk_id) for p in ranked]
        retrieved_scores = {
            str(p.chunk_id): float(getattr(p, "hybrid_score", 0.0) or 0.0)
            for p in ranked
        }

        compressed = list(ranked)
        was_compressed = False
        original_tokens = 0
        compressed_tokens = 0
        compression_ratio = 1.0
        try:
            compression_result, compressed_passages = pipeline.compressor.compress(
                ranked, query_text, FIXED_COMPRESSION_BUDGET_TOKENS
            )
            compressed = list(compressed_passages)
            was_compressed = bool(getattr(compression_result, "was_compressed", False))
            original_tokens = int(getattr(compression_result, "original_tokens", 0) or 0)
            compressed_tokens = int(
                getattr(compression_result, "compressed_tokens", 0) or 0
            )
            raw_ratio = getattr(compression_result, "compression_ratio", None)
            compression_ratio = 1.0 if raw_ratio is None else float(raw_ratio)
        except Exception as exc:  # noqa: BLE001 - pass the ranked passages through
            stage_error = (
                type(exc).__name__
                if stage_error is None
                else stage_error + "; " + type(exc).__name__
            )
            compressed = list(ranked)

        assembled = self.assemble(compressed, query, FIXED_COMPRESSION_BUDGET_TOKENS)
        answer = generate_answer(pipeline, assembled, query, skip_generation)
        latency = elapsed_ms(started)

        metadata: Dict[str, Any] = {
            "strategy": "hybrid_rerank_fixed_compression",
            "top_k": int(FIXED_COMPRESSION_TOP_K),
            "compression_budget_tokens": int(FIXED_COMPRESSION_BUDGET_TOKENS),
            "candidate_count": len(candidates),
            "ranked_count": len(scored),
            "retained_passages": len(assembled.passages),
            "compressed": bool(was_compressed),
            "original_tokens": int(original_tokens),
            "compressed_tokens": int(compressed_tokens),
            "compression_ratio": float(compression_ratio),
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
