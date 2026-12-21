"""Shared deterministic fixtures for the Phase-6 test modules.

Everything here is offline and deterministic: the embedding encoder is a signed
hash-bag stub (no model download, no sentence-transformers), every storage path
is redirected inside the caller's pytest ``tmp_path`` and the LLM provider is
the mock provider. Nothing in this module touches the network or the
repository ``data/`` / ``experiments/`` trees.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.acwm.pipeline import ACWMPipeline
from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.chunker import Chunk
from app.utils.config import ACWMSettings

#: Query used by the baseline / query-endpoint tests.
QUERY = "What dataset was used for the evaluation?"

#: Eight small chunks across two documents (doc-a first, sorted by position).
CORPUS_TEXTS = (
    "The evaluation dataset used for this study was QASPER with five hundred twelve token chunks.",
    "Hybrid relevance ranking combines semantic similarity lexical overlap and informativeness.",
    "Diversity aware selection applies maximal marginal relevance with a lambda of zero point five.",
    "Conditional extractive compression runs only when the selected context exceeds the budget.",
    "The vector store defaults to FAISS with a persisted index directory.",
    "Embedding fallback vectors are deterministic hash embeddings and are not semantically meaningful.",
    "All automated tests run with the mock language model provider.",
    "Retained passages are reordered into document order before the answer is generated.",
)

#: Deterministic chunk ids, in document order, for :func:`make_chunks`.
DOC_A_IDS = ("a0", "a1", "a2", "a3")
DOC_B_IDS = ("b0", "b1", "b2", "b3")


class StubEncoder:
    """Signed hash-bag encoder: deterministic, offline, dimension configurable."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = int(dim)

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts: Any, **kwargs: Any) -> np.ndarray:
        out = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for word in str(text).lower().split():
                vec[abs(hash(word)) % self.dim] += 1.0 if hash(word) % 2 == 0 else -1.0
            norm = float(np.linalg.norm(vec))
            out.append(vec / norm if norm > 0 else vec)
        return np.asarray(out, dtype=np.float32)


def stub_embedding_service(dim: int = 16) -> EmbeddingService:
    """Embedding service backed by :class:`StubEncoder` (``is_fallback=False``)."""
    return EmbeddingService(model=StubEncoder(dim=dim), dimension=dim)


def make_settings(tmp_path: Path, **overrides: Any) -> ACWMSettings:
    """``ACWMSettings`` whose every storage path lives inside ``tmp_path``."""
    values: Dict[str, Any] = {
        "documents_path": str(tmp_path / "documents"),
        "processed_path": str(tmp_path / "processed"),
        "vector_store_path": str(tmp_path / "vector_store"),
        "experiments_path": str(tmp_path / "experiments"),
        "qasper_path": str(tmp_path / "qasper"),
        "llm_provider": "mock",
    }
    values.update(overrides)
    return ACWMSettings(**values)


def make_chunks() -> List[Chunk]:
    """Eight deterministic ``Chunk`` objects with explicit, non-zero token counts."""
    chunks: List[Chunk] = []
    ids = DOC_A_IDS + DOC_B_IDS
    for index, chunk_id in enumerate(ids):
        doc_id = "doc-a" if chunk_id.startswith("a") else "doc-b"
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                doc_filename="{0}.txt".format(doc_id),
                text=CORPUS_TEXTS[index],
                page_num=1 + (index % 2),
                position=index % 4,
                token_count=7 + 3 * index,
            )
        )
    return chunks


def chunk_lookup(chunks: List[Chunk]) -> Dict[str, Chunk]:
    """``chunk_id -> Chunk`` mapping in corpus order."""
    return {chunk.chunk_id: chunk for chunk in chunks}


def document_order_ids(chunks: List[Chunk]) -> List[str]:
    """Chunk ids in the Stage-8 order key: ``(doc_id, position, chunk_id)``."""
    return [
        chunk.chunk_id
        for chunk in sorted(chunks, key=lambda c: (c.doc_id, c.position, c.chunk_id))
    ]


def initialized_pipeline(
    tmp_path: Path,
    provider: Optional[Any] = None,
    chunks: Optional[List[Chunk]] = None,
) -> ACWMPipeline:
    """A pipeline with the stub encoder and both indexes built over the corpus."""
    pipeline = ACWMPipeline(
        make_settings(tmp_path),
        embedding_service=stub_embedding_service(),
        provider=provider,
    )
    pipeline.initialize_retrieval(list(chunks if chunks is not None else make_chunks()))
    return pipeline
