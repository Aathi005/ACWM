"""
ACWM 8-stage pipeline — Phase-1 contract-only stub.

This module defines the ``ACWMPipeline`` interface required by
``app.backend.main`` (``ACWMPipeline(cfg)`` -> ``initialize_retrieval(chunks)``
-> ``run(query=..., chunks_lookup=..., skip_generation=...)``).

Phase 1 is contract-only. No retrieval algorithms, hybrid scoring, MMR,
conditional compression, context assembly, or LLM calls are implemented;
``run`` raises ``NotImplementedError``. The full pipeline is implemented in
Phase 3.

Python 3.9.6 compatible: ``Optional``/``Union``/``Mapping`` from ``typing``;
no PEP 604 union syntax; no built-in generic subscripting.
"""

from typing import List, Mapping

from app.ingestion.chunker import Chunk
from app.utils.config import ACWMSettings

from app.acwm.schemas import PipelineResult

__all__ = ["ACWMPipeline", "NOT_IMPLEMENTED_MESSAGE"]

NOT_IMPLEMENTED_MESSAGE = (
    "ACWM 8-stage pipeline is contract-only in Phase 1; implemented in Phase 3"
)


class ACWMPipeline:
    """Interface-only ACWM pipeline (Phase 1 contract stub).

    Parameters
    ----------
    settings:
        ``ACWMSettings`` instance. The constructor stores it; it never
        instantiates ``ACWMSettings`` itself.
    """

    def __init__(self, settings: ACWMSettings) -> None:
        self.settings = settings

    def initialize_retrieval(self, chunks: List[Chunk]) -> None:
        """No-op stub. No retrieval index is built in Phase 1; never raises."""
        return None

    def run(
        self,
        query: str,
        chunks_lookup: Mapping[str, Chunk],
        skip_generation: bool = False,
    ) -> PipelineResult:
        """Contract-only stub. No fake ``PipelineResult`` is produced.

        Raises
        ------
        NotImplementedError
            Always; the 8-stage pipeline is implemented in Phase 3.
        """
        raise NotImplementedError(NOT_IMPLEMENTED_MESSAGE)
