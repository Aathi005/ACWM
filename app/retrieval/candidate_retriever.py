"""
Combined candidate retrieval — merges semantic and lexical results.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

from pydantic import BaseModel

logger = logging.getLogger("acwm.retrieval.candidate")


class CandidatePassage(BaseModel):
    """A retrieved candidate passage with metadata and scores."""
    chunk_id: str
    text: str
    doc_id: str
    doc_filename: str
    page_num: Optional[int] = None
    position: int = 0
    token_count: int = 0
    semantic_score: float = 0.0
    lexical_score: float = 0.0


class CandidateRetriever:
    """Retrieve an over-provisioned candidate pool using both semantic and lexical search."""

    def __init__(
        self,
        embedding_service,
        vector_retriever,
        lexical_retriever,
        candidate_pool_size: int = 20,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_retriever = vector_retriever
        self.lexical_retriever = lexical_retriever
        self.candidate_pool_size = candidate_pool_size

    def retrieve_candidates(
        self,
        query: str,
        chunks_lookup: Dict,
    ) -> List[CandidatePassage]:
        """Retrieve candidate passages from both semantic and lexical indices."""
        pool_size = self.candidate_pool_size

        # Semantic retrieval
        query_emb = self.embedding_service.embed_query(query)
        sem_results = self.vector_retriever.search(query_emb, top_k=pool_size)

        # Lexical retrieval
        lex_results = self.lexical_retriever.search(query, top_k=pool_size)

        # Merge — de-duplicate by chunk_id, keep max normalised score from each source
        sem_scores = {cid: score for cid, score in sem_results}
        lex_scores = {cid: score for cid, score in lex_results}

        all_ids = set(sem_scores.keys()) | set(lex_scores.keys())

        # Normalise each score set to [0, 1]
        sem_max = max(sem_scores.values()) if sem_scores else 1.0
        sem_min = min(sem_scores.values()) if sem_scores else 0.0
        lex_max = max(lex_scores.values()) if lex_scores else 1.0
        lex_min = min(lex_scores.values()) if lex_scores else 0.0
        sem_range = sem_max - sem_min if sem_max != sem_min else 1.0
        lex_range = lex_max - lex_min if lex_max != lex_min else 1.0

        candidates: List[CandidatePassage] = []
        for cid in all_ids:
            chunk = chunks_lookup.get(cid)
            if chunk is None:
                continue

            norm_sem = (sem_scores.get(cid, 0.0) - sem_min) / sem_range if cid in sem_scores else 0.0
            norm_lex = (lex_scores.get(cid, 0.0) - lex_min) / lex_range if cid in lex_scores else 0.0

            text = chunk.text if hasattr(chunk, 'text') else chunk.get('text', '')
            doc_id = chunk.doc_id if hasattr(chunk, 'doc_id') else chunk.get('doc_id', '')
            doc_fn = chunk.doc_filename if hasattr(chunk, 'doc_filename') else chunk.get('doc_filename', '')
            page = chunk.page_num if hasattr(chunk, 'page_num') else chunk.get('page_num')
            pos = chunk.position if hasattr(chunk, 'position') else chunk.get('position', 0)
            tc = chunk.token_count if hasattr(chunk, 'token_count') else chunk.get('token_count', 0)

            candidates.append(CandidatePassage(
                chunk_id=cid,
                text=text,
                doc_id=doc_id,
                doc_filename=doc_fn,
                page_num=page,
                position=pos,
                token_count=tc,
                semantic_score=norm_sem,
                lexical_score=norm_lex,
            ))

        # Sort by combined score, return top pool_size
        candidates.sort(key=lambda c: c.semantic_score + c.lexical_score, reverse=True)
        candidates = candidates[:pool_size]

        logger.info(
            "Candidate retrieval: %d semantic + %d lexical → %d merged candidates",
            len(sem_results), len(lex_results), len(candidates),
        )
        return candidates
