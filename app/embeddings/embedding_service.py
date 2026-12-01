"""
Embedding service used by semantic retrieval (and any embedding consumer).

Two modes:

1. **Real model** — an injected duck-typed encoder (``.encode(list) -> array``,
   optionally ``.get_sentence_embedding_dimension()``) or a lazily imported
   ``sentence_transformers.SentenceTransformer``. ``is_fallback`` is ``False``.
2. **Fallback** — no real encoder is available (e.g. ``sentence-transformers``
   / ``torch`` not installed). ``is_fallback`` is ``True`` and embeddings are
   deterministic pseudo-random vectors: **not semantically meaningful** and
   invalid as scientific evidence. Never download anything at runtime.

Fallback determinism: the RNG seed is derived from
``sha256(text)`` (not the salted built-in ``hash``), so the same text yields
byte-identical ``float32`` vectors in every process, on every run. Vectors are
L2-normalised so cosine similarity is well defined.

``torch`` / ``sentence_transformers`` are imported only inside a guarded
``try`` inside ``__init__`` — never at module import time.

Strict Python 3.9.6: ``Optional``/``Any``/``List`` from ``typing``; no PEP 604
unions; no lowercase builtin generics.
"""

import hashlib
import logging
from typing import Any, List, Optional

import numpy as np

logger = logging.getLogger("acwm.embeddings")

__all__ = ["EmbeddingService", "stable_seed"]

_DEFAULT_DIMENSION = 384


def stable_seed(text: str) -> int:
    """Process-independent RNG seed derived from ``text`` (sha256 based)."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31)


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation of a float32 2-D array (zero rows stay zero)."""
    v = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    safe = np.where(norms < 1e-10, np.float32(1.0), norms)
    return np.asarray(v / safe, dtype=np.float32)


class EmbeddingService:
    """Encode text into dense vectors with a pluggable / degraded backend."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        model: Optional[Any] = None,
        dimension: Optional[int] = None,
    ) -> None:
        self.model_name = model_name
        self._model: Optional[Any] = None
        self._is_fallback: bool = False

        if model is not None:
            self._model = model
            self._dimension = int(
                self._length_dimension(model) or dimension or _DEFAULT_DIMENSION
            )
            logger.info(
                "EmbeddingService using injected encoder '%s' (dimension=%d).",
                type(model).__name__,
                self._dimension,
            )
            return

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            logger.info("Loading embedding model '%s' ...", model_name)
            loaded = SentenceTransformer(model_name)
            self._model = loaded
            self._dimension = int(
                self._length_dimension(loaded) or dimension or _DEFAULT_DIMENSION
            )
            logger.info("Embedding model loaded. Dimension=%d", self._dimension)
        except Exception as exc:  # noqa: BLE001 - any failure means fallback mode
            self._model = None
            self._is_fallback = True
            self._dimension = int(dimension or _DEFAULT_DIMENSION)
            logger.warning(
                "sentence-transformers is unavailable (%s). Falling back to "
                "DETERMINISTIC HASH EMBEDDINGS (dimension=%d) that are NOT "
                "semantically meaningful: similarity values, retrieval quality "
                "and any evaluation metric built on them are scientifically "
                "invalid and must be labelled as placeholder results.",
                exc,
                self._dimension,
            )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def is_fallback(self) -> bool:
        """``True`` iff no real sentence-transformers model is loaded."""
        return self._is_fallback

    @property
    def is_mock(self) -> bool:
        """Legacy alias of :attr:`is_fallback` (identical value)."""
        return self._is_fallback

    def get_dimension(self) -> int:
        """Embedding dimensionality produced by this service."""
        return int(self._dimension)

    @staticmethod
    def _length_dimension(model: Any) -> Optional[int]:
        """Best-effort dimension from an encoder's declared metadata."""
        getter = getattr(model, "get_sentence_embedding_dimension", None)
        if not callable(getter):
            return None
        try:
            value = getter()
        except Exception:  # noqa: BLE001 - optional metadata
            return None
        try:
            dim = int(value)
        except (TypeError, ValueError):
            return None
        return dim if dim > 0 else None

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def embed_texts(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Encode ``texts`` into an ``(n, dimension)`` float32 array."""
        items = list(texts or [])
        if not items:
            return np.empty((0, self._dimension), dtype=np.float32)

        if self._model is None:
            return self._fallback_embeddings(items)
        return self._model_embeddings(items, batch_size)

    def _model_embeddings(self, texts: List[str], batch_size: int) -> np.ndarray:
        """Encode with the loaded/injected encoder, then L2-normalise."""
        try:
            raw = self._model.encode(list(texts), batch_size=batch_size)
        except TypeError:
            # Minimal duck-typed stub without batch_size support.
            raw = self._model.encode(list(texts))
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(
                f"encoder returned shape {arr.shape}; expected (n, dimension)"
            )
        if arr.shape[1] != self._dimension:
            logger.warning(
                "Encoder returned dimension %d but EmbeddingService reports %d; "
                "pass `dimension=` to align with the vector store.",
                arr.shape[1],
                self._dimension,
            )
        return _l2_normalise(arr)

    def _fallback_embeddings(self, texts: List[str]) -> np.ndarray:
        """Deterministic sha256-seeded pseudo-random unit vectors."""
        out = np.empty((len(texts), self._dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            rng = np.random.RandomState(stable_seed(text))
            out[i] = rng.randn(self._dimension).astype(np.float32)
        return _l2_normalise(out)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a ``(dimension,)`` vector."""
        return self.embed_texts([query])[0]

    # ------------------------------------------------------------------
    # Similarity helpers
    # ------------------------------------------------------------------

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two vectors."""
        a_flat = np.asarray(a, dtype=np.float32).ravel()
        b_flat = np.asarray(b, dtype=np.float32).ravel()
        norm_a = float(np.linalg.norm(a_flat))
        norm_b = float(np.linalg.norm(b_flat))
        if norm_a < 1e-10 or norm_b < 1e-10:
            return 0.0
        return float(np.dot(a_flat, b_flat) / (norm_a * norm_b))

    def batch_similarity(
        self, query_emb: np.ndarray, passage_embs: np.ndarray
    ) -> np.ndarray:
        """Cosine similarity between one query and many passages."""
        passages = np.asarray(passage_embs, dtype=np.float32)
        if passages.ndim == 1:
            passages = passages.reshape(1, -1)
        if passages.shape[0] == 0:
            return np.array([], dtype=np.float32)
        q = np.asarray(query_emb, dtype=np.float32).ravel()
        q_norm = float(np.linalg.norm(q))
        if q_norm < 1e-10:
            return np.zeros(passages.shape[0], dtype=np.float32)
        q_normalised = q / q_norm
        p_norms = np.maximum(
            np.linalg.norm(passages, axis=1, keepdims=True), np.float32(1e-10)
        )
        p_normalised = passages / p_norms
        return np.dot(p_normalised, q_normalised).astype(np.float32)
