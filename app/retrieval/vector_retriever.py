"""
Semantic retrieval adapter over the Phase-2 ``FAISSVectorStore``.

``VectorRetriever`` owns **no** index logic of its own: every build, add,
remove, search, similarity and persistence operation is delegated to
``app.vector_store.faiss_store.FAISSVectorStore`` (``IndexFlatIP`` over
L2-normalised ``float32`` vectors, so inner product == cosine similarity).

The class therefore acts as the pipeline-facing facade that
``CandidateRetriever`` and the ACWM stages talk to, returning plain
``(chunk_id, score)`` tuples instead of ``VectorMatch`` objects.

Persistence layout is the store directory (``<store_path>/faiss.index``,
``embeddings.npy``, ``metadata.json``); ``store_path`` is a *directory*, not a
file. The legacy Phase-1 ``index_path`` argument (a ``*.index`` file path) is
still accepted and mapped to its parent directory.

``metadata_from_chunk`` is re-exported so callers can convert
``app.ingestion.chunker.Chunk`` objects into ``ChunkMetadata`` without
importing the vector-store layer directly; ``build_from_chunks`` uses it for
the whole corpus in one call.

Strict Python 3.9.6: ``Optional``/``Union``/``List``/``Tuple``/``Any`` from
``typing``; no PEP 604 unions; no lowercase builtin generics.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from app.utils.config import get_settings
from app.vector_store.base import ChunkMetadata
from app.vector_store.faiss_store import FAISSVectorStore, metadata_from_chunk

logger = logging.getLogger("acwm.retrieval.vector")

__all__ = ["VectorRetriever", "metadata_from_chunk"]

_DEFAULT_DIMENSION = 384


def _resolve_store_dir(
    index_path: Optional[str], store_path: Optional[Union[str, Path]]
) -> Path:
    """Resolve the persistence directory.

    The store directory always wins: if only a legacy ``*.index`` file path is
    supplied, its parent directory is used. Paths without a suffix are treated
    as directories.
    """
    if store_path is not None:
        return Path(store_path)
    if index_path:
        p = Path(index_path)
        return p.parent if p.suffix else p
    return Path(get_settings().resolved_vector_store_path)


def _chunk_metadata(chunk: Any) -> ChunkMetadata:
    """``metadata_from_chunk`` for ``Chunk``-like objects, dict fallback."""
    if isinstance(chunk, dict):
        position = chunk.get("position", chunk.get("chunk_index", 0)) or 0
        page = chunk.get("page_num", chunk.get("page"))
        return ChunkMetadata(
            chunk_id=str(chunk.get("chunk_id")),
            doc_id=chunk.get("doc_id", "") or "",
            doc_filename=chunk.get("doc_filename", "") or "",
            chunk_index=int(position),
            page=None if page is None else int(page),
            token_count=int(chunk.get("token_count", 0) or 0),
            section=chunk.get("section", None),
            text=chunk.get("text", "") or "",
        )
    return metadata_from_chunk(chunk)


class VectorRetriever:
    """Thin facade over ``FAISSVectorStore`` returning ``(id, score)`` tuples."""

    def __init__(
        self,
        dimension: Optional[int] = None,
        index_path: Optional[str] = None,
        store_path: Optional[Union[str, Path]] = None,
        store: Optional[FAISSVectorStore] = None,
    ) -> None:
        # Dimension resolution: explicit > settings > 384.
        resolved_dimension = int(
            dimension
            if dimension is not None
            else getattr(get_settings(), "embedding_dimension", _DEFAULT_DIMENSION)
            or _DEFAULT_DIMENSION
        )
        if resolved_dimension <= 0:
            raise ValueError(f"dimension must be positive, got {resolved_dimension}")

        if store is not None:
            self._store = store
        else:
            from app.vector_store.factory import create_vector_store

            self._store = create_vector_store(
                dimension=resolved_dimension,
                store_path=_resolve_store_dir(index_path, store_path),
            )
        logger.debug(
            "VectorRetriever over FAISSVectorStore(dimension=%d, path=%s)",
            self._store.dimension,
            getattr(self._store, "store_path", "pgvector"),
        )

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def dimension(self) -> int:
        """Embedding dimensionality of the backing store."""
        return int(self._store.dimension)

    @property
    def store(self) -> FAISSVectorStore:
        """The delegated Phase-2 vector store."""
        return self._store

    @property
    def index_size(self) -> int:
        """Number of vectors currently indexed."""
        return int(self._store.index_size)

    # ------------------------------------------------------------------
    # Index lifecycle (delegated)
    # ------------------------------------------------------------------

    def build_index(
        self, embeddings: np.ndarray, chunk_ids: List[str], metadata: Any = None
    ) -> None:
        """Build a fresh index, replacing any prior index."""
        self._store.build_index(embeddings, chunk_ids, metadata=metadata)

    def add_vectors(
        self, embeddings: np.ndarray, chunk_ids: List[str], metadata: Any = None
    ) -> None:
        """Append vectors/ids (and optional metadata) to the index."""
        self._store.add_vectors(embeddings, chunk_ids, metadata=metadata)

    def remove_vectors(self, chunk_ids: List[str]) -> None:
        """Remove vectors by ``chunk_id`` (store rebuilds internally)."""
        self._store.remove_vectors(chunk_ids)

    def rebuild_index(
        self, embeddings: np.ndarray, chunk_ids: List[str], metadata: Any = None
    ) -> None:
        """Rebuild from scratch with the given vectors and ids."""
        self._store.rebuild_index(embeddings, chunk_ids, metadata=metadata)

    def build_from_chunks(self, chunks: List[Any], embeddings: np.ndarray) -> None:
        """Build the index from ``Chunk``-like objects and their embeddings.

        ``Chunk`` objects are converted with ``metadata_from_chunk`` (so
        ``doc_id``/``chunk_index``/``page``/``token_count``/``text`` are
        populated); plain dicts with the same keys are also accepted.
        """
        chunk_ids: List[str] = []
        metadata: Dict[str, ChunkMetadata] = {}
        for chunk in chunks:
            meta = _chunk_metadata(chunk)
            chunk_ids.append(str(meta.chunk_id))
            metadata[str(meta.chunk_id)] = meta
        self._store.build_index(embeddings, chunk_ids, metadata=metadata)

    # ------------------------------------------------------------------
    # Search / retrieval
    # ------------------------------------------------------------------

    def search(
        self, query_embedding: np.ndarray, top_k: int = 20
    ) -> List[Tuple[str, float]]:
        """Return ``(chunk_id, score)`` pairs, highest score first."""
        matches = self._store.search(query_embedding, top_k=top_k)
        return [(m.chunk_id, float(m.score)) for m in matches]

    def get_vector(self, chunk_id: str) -> Optional[np.ndarray]:
        """Stored L2-normalised vector for ``chunk_id``, or ``None``."""
        return self._store.get_vector(chunk_id)

    def get_vectors(self, chunk_ids: List[str]) -> np.ndarray:
        """Stored vectors for ``chunk_ids`` (order preserved)."""
        return self._store.get_vectors(chunk_ids)

    def pairwise_similarity(self, a: str, b: str) -> float:
        """Cosine similarity between two stored vectors (0.0 if unknown)."""
        return float(self._store.pairwise_similarity(a, b))

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_index(self) -> None:
        """Persist index + embeddings + metadata to the store directory."""
        self._store.save_index()

    def load_index(self) -> bool:
        """Load a persisted index; ``False`` if missing/corrupt."""
        return bool(self._store.load_index())
