"""
FAISS-based vector retrieval with numpy fallback.

Builds and persists a flat inner-product index over L2-normalised passage
embeddings so that nearest-neighbour search returns cosine similarities.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("acwm.retrieval.vector")


class VectorRetriever:
    """Semantic nearest-neighbour retrieval over passage embeddings."""

    def __init__(
        self,
        dimension: int = 384,
        index_path: str = "data/vector_store/faiss.index",
    ) -> None:
        self.dimension = dimension
        self._index_path = Path(index_path)
        self._meta_path = self._index_path.with_suffix(".meta.json")

        # Try FAISS; fall back to brute-force numpy
        self._faiss = None
        self._index = None
        try:
            import faiss  # type: ignore
            self._faiss = faiss
            logger.info("FAISS available — using IndexFlatIP (dim=%d)", dimension)
        except ImportError:
            logger.warning("FAISS not installed; using numpy brute-force search.")

        # Chunk-id bookkeeping
        self._chunk_ids: List[str] = []
        self._id_to_pos: Dict[str, int] = {}
        # numpy fallback storage
        self._vectors: Optional[np.ndarray] = None

    # ── Build / add / remove ──────────────────────────────────────

    def build_index(self, embeddings: np.ndarray, chunk_ids: List[str]) -> None:
        """Build a fresh index from scratch."""
        embeddings = self._normalise(embeddings)
        self._chunk_ids = list(chunk_ids)
        self._id_to_pos = {cid: i for i, cid in enumerate(self._chunk_ids)}

        if self._faiss is not None:
            self._index = self._faiss.IndexFlatIP(self.dimension)
            self._index.add(embeddings)
        else:
            self._vectors = embeddings.copy()

        logger.info("Index built with %d vectors.", len(chunk_ids))

    def add_vectors(self, embeddings: np.ndarray, chunk_ids: List[str]) -> None:
        """Add vectors to an existing index."""
        embeddings = self._normalise(embeddings)
        start = len(self._chunk_ids)
        self._chunk_ids.extend(chunk_ids)
        for i, cid in enumerate(chunk_ids):
            self._id_to_pos[cid] = start + i

        if self._faiss is not None and self._index is not None:
            self._index.add(embeddings)
        else:
            if self._vectors is None:
                self._vectors = embeddings.copy()
            else:
                self._vectors = np.vstack([self._vectors, embeddings])

    def remove_vectors(self, chunk_ids: List[str]) -> None:
        """Remove vectors by chunk_id (requires a full rebuild)."""
        ids_to_remove = set(chunk_ids)
        keep_mask = [cid not in ids_to_remove for cid in self._chunk_ids]

        if self._faiss is not None and self._index is not None:
            all_vecs = self._faiss.rev_swig_ptr(
                self._index.get_xb(), self._index.ntotal * self.dimension
            ).reshape(-1, self.dimension).copy()
            kept_vecs = all_vecs[keep_mask]
            kept_ids = [cid for cid, k in zip(self._chunk_ids, keep_mask) if k]
            self.build_index(kept_vecs, kept_ids)
        else:
            if self._vectors is not None:
                kept_vecs = self._vectors[keep_mask]
                kept_ids = [cid for cid, k in zip(self._chunk_ids, keep_mask) if k]
                self._vectors = kept_vecs
                self._chunk_ids = kept_ids
                self._id_to_pos = {cid: i for i, cid in enumerate(self._chunk_ids)}

    def rebuild_index(self, embeddings: np.ndarray, chunk_ids: List[str]) -> None:
        self.build_index(embeddings, chunk_ids)

    # ── Search ────────────────────────────────────────────────────

    def search(self, query_embedding: np.ndarray, top_k: int = 20) -> List[Tuple[str, float]]:
        """Return (chunk_id, score) pairs, highest score first."""
        if not self._chunk_ids:
            return []

        q = self._normalise(query_embedding.reshape(1, -1))
        top_k = min(top_k, len(self._chunk_ids))

        if self._faiss is not None and self._index is not None:
            scores, indices = self._index.search(q, top_k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if 0 <= idx < len(self._chunk_ids):
                    results.append((self._chunk_ids[idx], float(score)))
            return results

        # numpy fallback
        if self._vectors is None:
            return []
        similarities = np.dot(self._vectors, q.T).flatten()
        top_indices = np.argsort(-similarities)[:top_k]
        return [(self._chunk_ids[i], float(similarities[i])) for i in top_indices]

    # ── Persistence ───────────────────────────────────────────────

    def save_index(self) -> None:
        self._index_path.parent.mkdir(parents=True, exist_ok=True)

        if self._faiss is not None and self._index is not None:
            self._faiss.write_index(self._index, str(self._index_path))
        elif self._vectors is not None:
            np.save(str(self._index_path) + ".npy", self._vectors)

        self._meta_path.write_text(
            json.dumps({"chunk_ids": self._chunk_ids, "dimension": self.dimension}),
            encoding="utf-8",
        )
        logger.info("Index saved to %s", self._index_path)

    def load_index(self) -> bool:
        if not self._meta_path.exists():
            return False
        try:
            meta = json.loads(self._meta_path.read_text("utf-8"))
            self._chunk_ids = meta["chunk_ids"]
            self._id_to_pos = {cid: i for i, cid in enumerate(self._chunk_ids)}
            self.dimension = meta.get("dimension", self.dimension)

            if self._faiss is not None and self._index_path.exists():
                self._index = self._faiss.read_index(str(self._index_path))
            elif Path(str(self._index_path) + ".npy").exists():
                self._vectors = np.load(str(self._index_path) + ".npy")
            logger.info("Index loaded: %d vectors", len(self._chunk_ids))
            return True
        except Exception as exc:
            logger.warning("Failed to load index: %s", exc)
            return False

    # ── Helpers ───────────────────────────────────────────────────

    @staticmethod
    def _normalise(vectors: np.ndarray) -> np.ndarray:
        v = np.asarray(vectors, dtype=np.float32)
        if v.ndim == 1:
            v = v.reshape(1, -1)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        return v / norms

    @property
    def index_size(self) -> int:
        return len(self._chunk_ids)
