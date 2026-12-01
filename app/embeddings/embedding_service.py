"""
Embedding service using Sentence-Transformers.

Provides semantic vector representations for passages and queries.
Falls back to random embeddings with a warning when sentence-transformers is unavailable.
"""
from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger("acwm.embeddings")


class EmbeddingService:
    """Encode text into dense vectors using a Sentence-Transformer model."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._dimension: int = 384
        self._is_mock = False

        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model '%s' ...", model_name)
            self._model = SentenceTransformer(model_name)
            self._dimension = self._model.get_sentence_embedding_dimension()
            logger.info("Embedding model loaded. Dimension=%d", self._dimension)
        except Exception as exc:
            logger.warning(
                "sentence-transformers unavailable (%s). "
                "Using random embedding fallback (dimension=%d). "
                "Results will NOT be semantically meaningful.",
                exc, self._dimension,
            )
            self._is_mock = True

    @property
    def is_mock(self) -> bool:
        return self._is_mock

    def get_dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Encode a list of texts into an (N, D) numpy array."""
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)

        if self._model is not None:
            embeddings = self._model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=len(texts) > 100,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return np.asarray(embeddings, dtype=np.float32)

        # Fallback: deterministic pseudo-random embeddings based on text hash
        rng = np.random.RandomState(42)
        embs = []
        for t in texts:
            seed = hash(t) % (2**31)
            rng_local = np.random.RandomState(seed)
            vec = rng_local.randn(self._dimension).astype(np.float32)
            vec /= np.linalg.norm(vec) + 1e-10
            embs.append(vec)
        return np.array(embs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a (D,) vector."""
        result = self.embed_texts([query])
        return result[0]

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two vectors."""
        a_flat = a.flatten()
        b_flat = b.flatten()
        norm_a = np.linalg.norm(a_flat)
        norm_b = np.linalg.norm(b_flat)
        if norm_a < 1e-10 or norm_b < 1e-10:
            return 0.0
        return float(np.dot(a_flat, b_flat) / (norm_a * norm_b))

    def batch_similarity(self, query_emb: np.ndarray, passage_embs: np.ndarray) -> np.ndarray:
        """Cosine similarity between a query and multiple passages."""
        if passage_embs.shape[0] == 0:
            return np.array([], dtype=np.float32)
        q = query_emb.flatten()
        q_norm = np.linalg.norm(q)
        if q_norm < 1e-10:
            return np.zeros(passage_embs.shape[0], dtype=np.float32)
        q_normalized = q / q_norm
        p_norms = np.linalg.norm(passage_embs, axis=1, keepdims=True)
        p_norms = np.maximum(p_norms, 1e-10)
        p_normalized = passage_embs / p_norms
        return np.dot(p_normalized, q_normalized).astype(np.float32)
