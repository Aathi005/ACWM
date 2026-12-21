"""
Baseline 2 — Full-Context Input.

Semantics
---------
* Retrieval: none. **Every** chunk in ``chunks_lookup`` is placed in the prompt.
* No hybrid re-ranking, no MMR, no adaptive budget, no compression.
* Context order is original document order (via ``ContextAssembler``).

This is the naive "stuff the whole corpus in the window" control that ACWM's
token-reduction numbers are measured against.

``retrieved_ids`` is populated with the chunk ids **in document order** (there
is no relevance ranking to speak of). Consequently ``Recall@5`` for this
baseline is only a sanity check on whether gold evidence happens to sit in the
first five document-order chunks — it is *not* a retrieval-quality claim.
``retrieved_scores`` stays empty because nothing is scored. Both choices are
recorded here so the benchmark numbers are not over-interpreted.

Python 3.9.6: no PEP 604 unions, no lowercase builtin generics.
"""

from typing import Any, Dict, List, Mapping

from app.baselines.base import (
    BaseBaseline,
    BaselineResult,
    elapsed_ms,
    generate_answer,
    new_timer,
    passage_from_chunk,
)

__all__ = ["FullContextBaseline"]


class FullContextBaseline(BaseBaseline):
    """Prompt every chunk in the corpus, in document order."""

    name = "full_context"

    def run(
        self,
        query: str,
        chunks_lookup: Mapping[str, Any],
        skip_generation: bool = False,
    ) -> BaselineResult:
        started = new_timer()
        lookup = chunks_lookup or {}

        passages: List[Any] = []
        seen: Dict[str, int] = {}
        for chunk_id, chunk in lookup.items():
            cid = str(chunk_id)
            if cid in seen:
                continue
            seen[cid] = len(passages)
            passages.append(passage_from_chunk(chunk))

        assembled = self.assemble(passages, query, 0)
        answer = generate_answer(self.pipeline, assembled, query, skip_generation)
        latency = elapsed_ms(started)

        retrieved_ids = [
            str(getattr(passage, "chunk_id", "") or "")
            for passage in assembled.passages
        ]

        metadata: Dict[str, Any] = {
            "strategy": "full_context",
            "corpus_chunks": len(lookup),
            "retained_passages": len(assembled.passages),
            "recall_note": (
                "full-context retrieves everything; Recall@5 uses the first five "
                "document-order chunks and is a sanity check only"
            ),
        }

        return self.make_result(
            method=self.name,
            query=query,
            assembled=assembled,
            retrieved_ids=retrieved_ids,
            retrieved_scores={},
            answer=answer,
            latency_ms=latency,
            extra_metadata=metadata,
        )
