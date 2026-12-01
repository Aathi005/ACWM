"""
Phase-1 persistence contracts for ACWM vector storage.

This module defines *contracts only* — no FAISS/Chroma implementation,
no SQL, no ranking/MMR/compression, no persistence side effects.

`VectorStore` is a `typing.Protocol`, so any backend can satisfy it
structurally without inheriting from a base class.

Storage invariants implied by the contract (not implemented here):
  - embeddings are stored L2-normalised `numpy.ndarray` (dtype float32),
  - `VECTOR_STORE_TYPE=faiss` remains the default backend selector
    (see `app.utils.config`); semantic search uses L2-normalised
    `IndexFlatIP` cosine-similarity when FAISS is wired in Phase 2,
  - `search` returns `VectorMatch` results; callers (retrieval layer)
    own ranking/MMR, not the store.

Strict Python 3.9.6: `Optional`/`Union`/`List`/`Dict`/`Tuple`/`Type`/
`Mapping`/`Any`/`Literal` from `typing`; no Python-3.10 union syntax;
no lowercase builtin generics; no stringized-annotation import.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Protocol, Tuple, Type, Union, runtime_checkable

import numpy as np
from pydantic import BaseModel

__all__ = [
    "ChunkMetadata",
    "VectorRecord",
    "VectorMatch",
    "VectorStore",
]


class ChunkMetadata(BaseModel):
    """Pydantic v2 model describing a single embedded chunk.

    Maps 1:1 with `app.ingestion.chunker.Chunk` fields plus vector-store
    bookkeeping. `chunk_index` corresponds to `Chunk.position`.
    """

    chunk_id: str
    doc_id: str
    doc_filename: str
    chunk_index: int
    page: Optional[int] = None
    token_count: int = 0
    section: Optional[str] = None
    text: str = ""


@dataclass(frozen=True)
class VectorRecord:
    """An embedding plus its chunk metadata, ready to upsert.

    `embedding` is a `numpy.ndarray`; Phase-1 implementations are
    expected to L2-normalise it before storing. `@dataclass(frozen=True)`
    avoids Pydantic arbitrary-type handling for `np.ndarray`.
    """

    chunk_id: str
    embedding: np.ndarray
    metadata: ChunkMetadata


@dataclass(frozen=True)
class VectorMatch:
    """A single search hit returned by `VectorStore.search`.

    `score` is backend-defined similarity (cosine on L2-normalised
    vectors for `IndexFlatIP`); `position` is the match's rank/position
    in the returned list (0-based). Ordering/ranking policy is owned by
    the retrieval layer, not the store.
    """

    chunk_id: str
    score: float
    metadata: ChunkMetadata
    position: int = 0


@runtime_checkable
class VectorStore(Protocol):
    """Structural contract for a replaceable vector store backend.

    Phase 1 defines the interface only. No concrete persistence is
    provided; `VECTOR_STORE_TYPE=faiss` remains the configured default
    without implying a concrete backend implementation exists yet.

    Errors (missing/corrupt index, dimension mismatch, unknown
    chunk_id, persistence I/O failure) must be handled explicitly by
    implementations; `load_index` reports failure via `False` rather
    than silently returning a partial index.
    """

    # Number of embedding dimensions expected per vector.
    dimension: int

    def build_index(self, embeddings: np.ndarray, chunk_ids: List[str]) -> None:
        """Build a fresh index from `embeddings` (shape [n, dimension]).

        `chunk_ids[i]` names `embeddings[i]`. Replaces any prior index.
        """
        ...

    def add_vectors(self, embeddings: np.ndarray, chunk_ids: List[str]) -> None:
        """Append vectors to an existing index; `chunk_ids[i]` names `embeddings[i]`."""
        ...

    def remove_vectors(self, chunk_ids: List[str]) -> None:
        """Remove vectors by `chunk_id` (may require an internal rebuild)."""
        ...

    def rebuild_index(self, embeddings: np.ndarray, chunk_ids: List[str]) -> None:
        """Rebuild from scratch with the given vectors and `chunk_ids`."""
        ...

    def search(self, query_embedding: np.ndarray, top_k: int = 20) -> List[VectorMatch]:
        """Return up to `top_k` `VectorMatch` results, highest score first.

        Empty index returns `[]`. `CANDIDATE_POOL_SIZE=20` is the ACWM
        default `top_k`; no ranking/MMR is applied by the store.
        """
        ...

    def get_vector(self, chunk_id: str) -> Optional[np.ndarray]:
        """Return the stored (L2-normalised) vector, or `None` if unknown."""
        ...

    def get_vectors(self, chunk_ids: List[str]) -> np.ndarray:
        """Return stored vectors for `chunk_ids` (shape [n, dimension]).

        Order matches `chunk_ids`. Used for MMR pairwise similarity
        without recomputing embeddings.
        """
        ...

    def pairwise_similarity(self, a: str, b: str) -> float:
        """Cosine similarity between stored vectors `a` and `b`."""
        ...

    def save_index(self, path: Optional[Path] = None) -> None:
        """Persist index + metadata to `path` (or configured store path)."""
        ...

    def load_index(self, path: Optional[Path] = None) -> bool:
        """Load a persisted index; `True` on success, `False` if
        missing/corrupt/unreadable (never silently partial)."""
        ...

    def clear(self) -> None:
        """Drop all vectors and metadata, returning to an empty index."""
        ...

    @property
    def index_size(self) -> int:
        """Number of vectors currently in the index."""
        ...
