"""
Retrieval layer for ACWM.

* :class:`~app.retrieval.vector_retriever.VectorRetriever` — facade over the
  Phase-2 ``FAISSVectorStore`` (semantic search, persistence, pairwise cosine).
* :class:`~app.retrieval.lexical_retriever.LexicalRetriever` — BM25 keyword
  retrieval over ``Chunk`` objects or dicts.
* :class:`~app.retrieval.candidate_retriever.CandidateRetriever` — Stage 3
  over-provisioned candidate pool (semantic + lexical merged and normalised).

Ranking, MMR, compression and assembly live in ``app.acwm``, not here.
"""

from app.retrieval.candidate_retriever import CandidatePassage, CandidateRetriever
from app.retrieval.lexical_retriever import LexicalRetriever
from app.retrieval.vector_retriever import VectorRetriever, metadata_from_chunk

__all__ = [
    "VectorRetriever",
    "LexicalRetriever",
    "CandidateRetriever",
    "CandidatePassage",
    "metadata_from_chunk",
]
