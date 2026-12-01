"""
FAISS-backed ``VectorStore`` (Phase 2).

Semantic search uses a flat inner-product index (``faiss.IndexFlatIP``) over
L2-normalised ``float32`` embeddings, so inner product == cosine similarity.
Zero vectors are left as zeros (they match nothing / score 0.0).

Persistence layout (under a store directory; created on save):

    <store_path>/faiss.index      FAISS binary index (``faiss.write_index``)
    <store_path>/embeddings.npy   float32 array, shape [n, dimension]
    <store_path>/metadata.json    {"dimension", "chunk_ids", "records"}

Persisted record keys (per chunk, index order):
    doc_id, chunk_id, position, page_num, token_count, section, doc_filename,
    text, chunk_index, page
where ``position == chunk_index`` and ``page_num == page``. On load,
``ChunkMetadata(chunk_index=position, page=page_num, ...)`` is reconstructed.

``load_index`` never raises: missing dir/files, corrupt JSON, ``faiss`` read
failure, corrupt ``.npy``, or count/dimension mismatch all return ``False`` and
never leave partial state (everything is built in temporaries and committed
only on full success).

Storage is replaceable behind ``app.vector_store.base.VectorStore``. This
module does NOT implement ranking, MMR, context compression, API routes, or UI.

Strict Python 3.9.6: ``Optional``/``Union``/``List``/``Dict``/``Tuple``/``Any``
from ``typing``; no ``X | Y``; no lowercase builtin generics; no
``from __future__ import annotations``.
"""

import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import faiss
import numpy as np

from app.vector_store.base import ChunkMetadata, VectorMatch, VectorRecord, VectorStore

logger = logging.getLogger(__name__)

__all__ = [
    "FAISSVectorStore",
    "metadata_from_chunk",
    "INDEX_FILENAME",
    "EMBEDDINGS_FILENAME",
    "METADATA_FILENAME",
]

INDEX_FILENAME = "faiss.index"
EMBEDDINGS_FILENAME = "embeddings.npy"
METADATA_FILENAME = "metadata.json"

# Resolve repo root: app/vector_store/faiss_store.py -> .../ACWM
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_STORE_DIR = _PROJECT_ROOT / "data" / "vector_store"

# Type for the optional metadata argument accepted by build/add/rebuild.
MetadataArg = Optional[Union[Dict[str, ChunkMetadata], List[ChunkMetadata]]]


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Return float32 copy with each row L2-normalised; zero rows stay zero."""
    v = np.asarray(vectors, dtype=np.float32)
    if v.ndim != 2:
        raise ValueError(f"expected 2D array [n, dimension], got shape {v.shape}")
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    # Avoid divide-by-zero; zero vectors remain exactly zero.
    safe = np.where(norms == 0.0, np.float32(1.0), norms)
    out = v / safe
    return np.asarray(out, dtype=np.float32)


def _metadata_from_record(
    record: Dict[str, Any], chunk_id: str, fallback_chunk_index: int
) -> ChunkMetadata:
    """Reconstruct ``ChunkMetadata`` from a persisted record dict."""
    rec = record if isinstance(record, dict) else {}
    # position == chunk_index ; page_num == page
    if "position" in rec:
        chunk_index = rec.get("position")
    else:
        chunk_index = rec.get("chunk_index", fallback_chunk_index)
    if chunk_index is None:
        chunk_index = fallback_chunk_index
    if "page_num" in rec:
        page = rec.get("page_num")
    else:
        page = rec.get("page", None)
    return ChunkMetadata(
        chunk_id=rec.get("chunk_id", chunk_id) or chunk_id,
        doc_id=rec.get("doc_id", "") or "",
        doc_filename=rec.get("doc_filename", "") or "",
        chunk_index=int(chunk_index),
        page=page if page is None else int(page),
        token_count=int(rec.get("token_count", 0) or 0),
        section=rec.get("section", None),
        text=rec.get("text", "") or "",
    )


def metadata_from_chunk(chunk: Any) -> ChunkMetadata:
    """Build ``ChunkMetadata`` from an ``app.ingestion.chunker.Chunk``.

    ``ChunkMetadata.chunk_index`` <- ``Chunk.position``;
    ``ChunkMetadata.page`` <- ``Chunk.page_num``. ``Chunk`` has no section,
    so ``section`` is ``None``.
    """
    chunk_index = getattr(chunk, "position", None)
    if chunk_index is None:
        chunk_index = getattr(chunk, "chunk_index", 0)
    page = getattr(chunk, "page_num", None)
    if page is None:
        page = getattr(chunk, "page", None)
    return ChunkMetadata(
        chunk_id=getattr(chunk, "chunk_id"),
        doc_id=getattr(chunk, "doc_id", "") or "",
        doc_filename=getattr(chunk, "doc_filename", "") or "",
        chunk_index=int(chunk_index or 0),
        page=page if page is None else int(page),
        token_count=int(getattr(chunk, "token_count", 0) or 0),
        section=getattr(chunk, "section", None),
        text=getattr(chunk, "text", "") or "",
    )


class FAISSVectorStore:
    """``faiss.IndexFlatIP`` vector store with L2-normalised cosine search."""

    # Marker so ``metadata_from_chunk`` is reachable as a class/static method.
    metadata_from_chunk = staticmethod(metadata_from_chunk)

    def __init__(
        self,
        dimension: int = 384,
        store_path: Optional[Union[str, Path]] = None,
    ) -> None:
        dimension = int(dimension)
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}")
        self.dimension: int = dimension

        if store_path is None:
            self._store_path: Path = _DEFAULT_STORE_DIR
        else:
            self._store_path = Path(store_path)

        self._index: "faiss.IndexFlatIP" = faiss.IndexFlatIP(self.dimension)
        self._vectors: np.ndarray = np.zeros((0, self.dimension), dtype=np.float32)
        self._chunk_ids: List[str] = []
        self._id_to_pos: Dict[str, int] = {}
        self._metadata: Dict[str, ChunkMetadata] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _as_valid_embeddings(self, embeddings: Any, expected_n: int) -> np.ndarray:
        """Coerce to float32 [n, dimension]; validate shape; reject bad input."""
        try:
            arr = np.asarray(embeddings, dtype=np.float32)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"embeddings must be a numeric array [n, dimension]: {exc}") from exc
        if arr.ndim != 2:
            raise ValueError(
                f"embeddings must be 2D [n, dimension], got ndim={arr.ndim} shape={arr.shape}"
            )
        if arr.shape[1] != self.dimension:
            raise ValueError(
                f"embeddings dimension {arr.shape[1]} != store dimension {self.dimension}"
            )
        if arr.shape[0] != expected_n:
            raise ValueError(
                f"embeddings count {arr.shape[0]} != len(chunk_ids) {expected_n}"
            )
        return arr

    @staticmethod
    def _check_ids(chunk_ids: List[str]) -> None:
        # Reject duplicate chunk ids within the batch.
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError(f"duplicate chunk_id(s) in chunk_ids: {chunk_ids}")

    def _check_not_existing(self, chunk_ids: List[str]) -> None:
        clashes = [cid for cid in chunk_ids if cid in self._id_to_pos]
        if clashes:
            raise ValueError(f"chunk_id(s) already present in index: {clashes}")

    def _default_metadata(self, chunk_id: str, chunk_index: int) -> ChunkMetadata:
        return ChunkMetadata(
            chunk_id=chunk_id,
            doc_id="",
            doc_filename="",
            chunk_index=int(chunk_index),
            page=None,
            token_count=0,
            section=None,
            text="",
        )

    def _coerce_metadata(self, value: Any, chunk_id: str, chunk_index_hint: int) -> ChunkMetadata:
        if isinstance(value, ChunkMetadata):
            m = value
        elif isinstance(value, dict):
            data = dict(value)
            data.setdefault("chunk_id", chunk_id)
            data.setdefault("doc_id", "")
            data.setdefault("doc_filename", "")
            data.setdefault("chunk_index", chunk_index_hint)
            m = ChunkMetadata.model_validate(data)
        else:
            raise TypeError(
                f"metadata for chunk_id '{chunk_id}' must be ChunkMetadata or dict, "
                f"got {type(value).__name__}"
            )
        # Keyed storage uses chunk_id; force consistency.
        return m.model_copy(update={"chunk_id": chunk_id})

    def _resolve_metadata(
        self, metadata: MetadataArg, chunk_ids: List[str], offset: int
    ) -> List[ChunkMetadata]:
        n = len(chunk_ids)
        result: List[ChunkMetadata] = []
        if metadata is None:
            for i, cid in enumerate(chunk_ids):
                result.append(self._default_metadata(cid, offset + i))
            return result
        if isinstance(metadata, dict):
            for i, cid in enumerate(chunk_ids):
                value = metadata.get(cid)
                if value is None:
                    result.append(self._default_metadata(cid, offset + i))
                else:
                    result.append(self._coerce_metadata(value, cid, offset + i))
            return result
        if isinstance(metadata, list):
            if len(metadata) != n:
                raise ValueError(
                    f"metadata list length {len(metadata)} != number of chunks {n}"
                )
            for i, cid in enumerate(chunk_ids):
                result.append(self._coerce_metadata(metadata[i], cid, offset + i))
            return result
        raise TypeError(
            "metadata must be None, Dict[str, ChunkMetadata], or List[ChunkMetadata], "
            f"got {type(metadata).__name__}"
        )

    def _fresh_index(self) -> "faiss.IndexFlatIP":
        return faiss.IndexFlatIP(self.dimension)

    # ------------------------------------------------------------------
    # Build / add / remove
    # ------------------------------------------------------------------

    def build_index(
        self,
        embeddings: np.ndarray,
        chunk_ids: List[str],
        metadata: MetadataArg = None,
    ) -> None:
        """Build a fresh index, replacing any prior index."""
        ids = list(chunk_ids)
        self._check_ids(ids)
        arr = self._as_valid_embeddings(embeddings, len(ids))
        vecs = _l2_normalize(arr)
        meta_list = self._resolve_metadata(metadata, ids, offset=0)

        index = self._fresh_index()
        if len(ids) > 0:
            index.add(vecs)

        self._index = index
        self._vectors = vecs.copy() if len(ids) > 0 else np.zeros((0, self.dimension), dtype=np.float32)
        self._chunk_ids = ids
        self._id_to_pos = {cid: i for i, cid in enumerate(ids)}
        self._metadata = {cid: m for cid, m in zip(ids, meta_list)}

    def rebuild_index(
        self,
        embeddings: np.ndarray,
        chunk_ids: List[str],
        metadata: MetadataArg = None,
    ) -> None:
        """Rebuild from scratch with the given vectors and ``chunk_ids``."""
        self.build_index(embeddings, chunk_ids, metadata=metadata)

    def add_vectors(
        self,
        embeddings: np.ndarray,
        chunk_ids: List[str],
        metadata: MetadataArg = None,
    ) -> None:
        """Append vectors; ``chunk_ids[i]`` names ``embeddings[i]``."""
        ids = list(chunk_ids)
        self._check_ids(ids)
        self._check_not_existing(ids)
        arr = self._as_valid_embeddings(embeddings, len(ids))
        vecs = _l2_normalize(arr)
        offset = len(self._chunk_ids)
        meta_list = self._resolve_metadata(metadata, ids, offset=offset)

        if len(ids) == 0:
            return

        self._index.add(vecs)
        if self._vectors.shape[0] == 0:
            self._vectors = vecs.copy()
        else:
            self._vectors = np.vstack([self._vectors, vecs]).astype(np.float32)
        start = len(self._chunk_ids)
        self._chunk_ids.extend(ids)
        for i, cid in enumerate(ids):
            self._id_to_pos[cid] = start + i
            self._metadata[cid] = meta_list[i]

    def add_records(self, records: List[VectorRecord]) -> None:
        """Add embeddings + metadata from ``VectorRecord`` objects."""
        if not records:
            return
        ids: List[str] = []
        embs: List[np.ndarray] = []
        metas: List[ChunkMetadata] = []
        for rec in records:
            cid = rec.chunk_id
            arr = np.asarray(rec.embedding, dtype=np.float32)
            if arr.ndim != 1 or arr.shape[0] != self.dimension:
                raise ValueError(
                    f"record '{cid}' embedding shape {arr.shape} != ({self.dimension},)"
                )
            ids.append(cid)
            embs.append(arr)
            metas.append(rec.metadata)
        stacked = np.stack(embs, axis=0).astype(np.float32)
        self.add_vectors(stacked, ids, metadata=metas)

    def remove_vectors(self, chunk_ids: List[str]) -> None:
        """Remove by ``chunk_id`` via clean rebuild; unknown ids are no-ops."""
        if not chunk_ids:
            return
        drop = set(chunk_ids)
        if not any(cid in self._id_to_pos for cid in drop):
            return
        keep_vecs: List[np.ndarray] = []
        keep_ids: List[str] = []
        keep_meta: List[ChunkMetadata] = []
        for i, cid in enumerate(self._chunk_ids):
            if cid in drop:
                continue
            keep_vecs.append(self._vectors[i].copy())
            keep_ids.append(cid)
            keep_meta.append(self._metadata.get(cid, self._default_metadata(cid, len(keep_ids) - 1)))

        if keep_vecs:
            kept = np.stack(keep_vecs, axis=0).astype(np.float32)
        else:
            kept = np.zeros((0, self.dimension), dtype=np.float32)

        index = self._fresh_index()
        if kept.shape[0] > 0:
            index.add(kept)
        self._index = index
        self._vectors = kept.copy()
        self._chunk_ids = keep_ids
        self._id_to_pos = {cid: i for i, cid in enumerate(keep_ids)}
        self._metadata = {cid: m for cid, m in zip(keep_ids, keep_meta)}

    def clear(self) -> None:
        """Drop all vectors and metadata; return to an empty index."""
        self._index = self._fresh_index()
        self._vectors = np.zeros((0, self.dimension), dtype=np.float32)
        self._chunk_ids = []
        self._id_to_pos = {}
        self._metadata = {}

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query_embedding: np.ndarray, top_k: int = 20) -> List[VectorMatch]:
        """Return up to ``top_k`` ``VectorMatch`` (highest score first).

        Empty index -> ``[]``; ``-1`` FAISS ids filtered; ``k`` clamped to
        ``ntotal``; ``position`` is 0-based rank; metadata attached.
        """
        ntotal = self.index_size
        if ntotal == 0:
            return []
        if top_k is None or int(top_k) <= 0:
            return []
        q = np.asarray(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        elif q.ndim == 2 and q.shape[0] == 1:
            pass
        else:
            raise ValueError(
                f"query_embedding must be 1D (dimension,) or 2D (1, dimension), got shape {q.shape}"
            )
        if q.shape[1] != self.dimension:
            raise ValueError(f"query dimension {q.shape[1]} != store dimension {self.dimension}")
        q = _l2_normalize(q)

        k = min(int(top_k), ntotal)
        if k <= 0:
            return []
        scores, indices = self._index.search(q, k)
        results: List[VectorMatch] = []
        for score, idx in zip(scores[0], indices[0]):
            idx = int(idx)
            if idx < 0 or idx >= len(self._chunk_ids):
                continue  # filter FAISS -1 padding
            cid = self._chunk_ids[idx]
            meta = self._metadata.get(cid, self._default_metadata(cid, idx))
            results.append(
                VectorMatch(
                    chunk_id=cid,
                    score=float(score),
                    metadata=meta,
                    position=len(results),
                )
            )
        return results

    # ------------------------------------------------------------------
    # Retrieval of stored vectors
    # ------------------------------------------------------------------

    def get_vector(self, chunk_id: str) -> Optional[np.ndarray]:
        """Return a copy of the stored L2-normalised vector, or ``None``."""
        pos = self._id_to_pos.get(chunk_id)
        if pos is None:
            return None
        return self._vectors[pos].copy()

    def get_vectors(self, chunk_ids: List[str]) -> np.ndarray:
        """Return stored vectors, shape [n, dimension], order-preserving.

        ``[]`` -> shape ``(0, dimension)``; ``KeyError`` on unknown id.
        """
        ids = list(chunk_ids)
        if len(ids) == 0:
            return np.zeros((0, self.dimension), dtype=np.float32)
        out = np.empty((len(ids), self.dimension), dtype=np.float32)
        for i, cid in enumerate(ids):
            pos = self._id_to_pos.get(cid)
            if pos is None:
                raise KeyError(cid)
            out[i] = self._vectors[pos]
        return out

    def pairwise_similarity(self, a: str, b: str) -> float:
        """Cosine on stored vectors (no re-embedding); ``0.0`` if unknown/empty."""
        pa = self._id_to_pos.get(a)
        pb = self._id_to_pos.get(b)
        if pa is None or pb is None:
            return 0.0
        va = self._vectors[pa]
        vb = self._vectors[pb]
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def get_metadata(self, chunk_id: str) -> Optional[ChunkMetadata]:
        """Return ``ChunkMetadata`` for ``chunk_id`` or ``None`` if unknown."""
        m = self._metadata.get(chunk_id)
        return m.model_copy() if m is not None else None

    def set_metadata(
        self, chunk_id: str, metadata: Union[ChunkMetadata, Dict[str, Any]]
    ) -> None:
        """Set/replace metadata for an existing ``chunk_id``.

        ``metadata`` may be a full ``ChunkMetadata`` or a dict. A dict is
        merged over current metadata (partial update). ``chunk_id`` inside is
        forced to match ``chunk_id``.
        """
        if chunk_id not in self._id_to_pos:
            raise KeyError(f"Unknown chunk_id: '{chunk_id}'")
        existing = self._metadata.get(chunk_id)
        if isinstance(metadata, ChunkMetadata):
            new = metadata
        elif isinstance(metadata, dict):
            if existing is not None:
                merged = existing.model_dump()
                merged.update(metadata)
                new = ChunkMetadata.model_validate(merged)
            else:
                data = dict(metadata)
                data.setdefault("doc_id", "")
                data.setdefault("doc_filename", "")
                data.setdefault("chunk_index", self._id_to_pos[chunk_id])
                new = ChunkMetadata.model_validate(data)
        else:
            raise TypeError(
                f"metadata must be ChunkMetadata or dict, got {type(metadata).__name__}"
            )
        new = new.model_copy(update={"chunk_id": chunk_id})
        self._metadata[chunk_id] = new

    @property
    def chunk_ids(self) -> List[str]:
        """Chunk ids in index order."""
        return list(self._chunk_ids)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _record(self, chunk_id: str) -> Dict[str, Any]:
        m = self._metadata.get(chunk_id)
        chunk_index = m.chunk_index if m is not None else self._id_to_pos.get(chunk_id, 0)
        page_num = m.page if m is not None else None
        position = int(chunk_index)  # position == chunk_index
        page = page_num              # page_num == page
        return {
            "doc_id": m.doc_id if m is not None else "",
            "chunk_id": chunk_id,
            "position": position,
            "page_num": page,
            "token_count": m.token_count if m is not None else 0,
            "section": m.section if m is not None else None,
            "doc_filename": m.doc_filename if m is not None else "",
            "text": m.text if m is not None else "",
            "chunk_index": position,
            "page": page,
        }

    def save_index(self, path: Optional[Union[str, Path]] = None) -> None:
        """Persist index + embeddings + metadata; create dirs as needed."""
        target = Path(path) if path is not None else self._store_path
        target.mkdir(parents=True, exist_ok=True)

        records = [self._record(cid) for cid in self._chunk_ids]
        payload = {
            "dimension": self.dimension,
            "chunk_ids": list(self._chunk_ids),
            "records": records,
        }

        # Build in a temp dir, then commit files into target on success.
        tmp_dir = Path(tempfile.mkdtemp(prefix=".faiss_save_"))
        try:
            faiss.write_index(self._index, str(tmp_dir / INDEX_FILENAME))
            np.save(str(tmp_dir / EMBEDDINGS_FILENAME), self._vectors.astype(np.float32))
            (tmp_dir / METADATA_FILENAME).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            for name in (INDEX_FILENAME, EMBEDDINGS_FILENAME, METADATA_FILENAME):
                src = tmp_dir / name
                dst = target / name
                shutil.copy2(str(src), str(dst))
        finally:
            shutil.rmtree(str(tmp_dir), ignore_errors=True)

    def load_index(self, path: Optional[Union[str, Path]] = None) -> bool:
        """Load persisted index; ``True`` on success, ``False`` if
        missing/corrupt/unreadable/dimension-or-count mismatch. Never raises;
        never leaves partial state."""
        target = Path(path) if path is not None else self._store_path
        try:
            index_file = target / INDEX_FILENAME
            emb_file = target / EMBEDDINGS_FILENAME
            meta_file = target / METADATA_FILENAME
            if not (index_file.is_file() and emb_file.is_file() and meta_file.is_file()):
                return False

            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                return False
            dimension = int(meta["dimension"])
            chunk_ids = list(meta["chunk_ids"])
            records = list(meta["records"])

            if dimension != self.dimension:
                return False
            n = len(chunk_ids)
            if len(records) != n:
                return False
            if len(set(chunk_ids)) != n:
                return False

            embeddings = np.load(str(emb_file), allow_pickle=False)
            embeddings = np.asarray(embeddings, dtype=np.float32)
            if embeddings.ndim != 2:
                return False
            if embeddings.shape != (n, self.dimension):
                return False

            loaded_index = faiss.read_index(str(index_file))  # may raise
            if int(loaded_index.d) != self.dimension:
                return False
            if int(loaded_index.ntotal) != n:
                return False

            new_chunk_ids = [str(c) for c in chunk_ids]
            new_id_to_pos = {cid: i for i, cid in enumerate(new_chunk_ids)}
            new_vectors = embeddings.copy()
            new_metadata: Dict[str, ChunkMetadata] = {}
            for i, cid in enumerate(new_chunk_ids):
                rec = records[i] if isinstance(records[i], dict) else {}
                m = _metadata_from_record(rec, cid, i)
                new_metadata[cid] = m.model_copy(update={"chunk_id": cid})

            # Commit only on full success.
            self._index = loaded_index
            self._vectors = new_vectors
            self._chunk_ids = new_chunk_ids
            self._id_to_pos = new_id_to_pos
            self._metadata = new_metadata
            return True
        except Exception as exc:  # noqa: BLE001 - robust load never raises
            logger.warning("Failed to load FAISS index from %s: %s", target, exc)
            return False

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    @property
    def index_size(self) -> int:
        """Number of vectors currently in the index."""
        return int(self._index.ntotal)

    @property
    def store_path(self) -> Path:
        """Configured persistence directory."""
        return self._store_path


# Structural check hint (no runtime requirement).
def _assert_vector_store(store: "FAISSVectorStore") -> VectorStore:  # pragma: no cover
    return store
