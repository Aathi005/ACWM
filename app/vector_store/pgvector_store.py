"""PostgreSQL + pgvector VectorStore adapter (Python 3.9+ compatible)."""

import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.vector_store.base import ChunkMetadata, VectorMatch, VectorStore

logger = logging.getLogger(__name__)

__all__ = ["PgVectorStore", "to_uuid"]

_ACWM_UUID_NS = uuid.UUID("a4b8f7e2-5d13-4c9a-9e21-8f0c3d7b2a11")
MetadataArg = Optional[Union[Dict[str, ChunkMetadata], List[ChunkMetadata]]]


def to_uuid(raw_id: str) -> str:
    """Normalize valid UUID strings or deterministically hash non-UUID IDs."""
    text = str(raw_id or "").strip()
    if not text:
        raise ValueError("ID cannot be empty")
    try:
        return str(uuid.UUID(text))
    except ValueError:
        return str(uuid.uuid5(_ACWM_UUID_NS, text))


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("expected 2D array [n, dimension], got shape {0}".format(arr.shape))
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms == 0.0, np.float32(1.0), norms)
    return np.asarray(arr / safe, dtype=np.float32)


def _configure_conn(conn: psycopg.Connection) -> None:
    register_vector(conn)


class PgVectorStore:
    """Neon/Postgres pgvector backend implementing the VectorStore protocol."""

    is_persistent: bool = True

    def __init__(
        self,
        dsn: str,
        tenant_id: str,
        dimension: int = 384,
        default_roles: Optional[List[str]] = None,
        max_pool_size: int = 5,
    ) -> None:
        if not dsn:
            raise ValueError("DATABASE_URL is required for PgVectorStore")
        self.dimension: int = int(dimension)
        self._dsn: str = dsn
        self._tenant_id: str = to_uuid(tenant_id)
        self._default_roles: List[str] = list(default_roles or ["user"])
        self._vec_cache: Dict[str, np.ndarray] = {}
        self._pool: ConnectionPool = ConnectionPool(
            conninfo=dsn,
            min_size=0,
            max_size=max_pool_size,
            configure=_configure_conn,
            check=ConnectionPool.check_connection,
        )

    def close(self) -> None:
        self._pool.close()

    def _set_tenant(self, cur: psycopg.Cursor) -> None:
        cur.execute(
            "SELECT set_config('app.current_tenant_id', %s, true)",
            (self._tenant_id,),
        )

    def _resolve_metadata_list(
        self, metadata: MetadataArg, chunk_ids: List[str]
    ) -> List[ChunkMetadata]:
        if metadata is None:
            raise ValueError(
                "PgVectorStore requires metadata containing doc_id for every chunk."
            )
        items: List[ChunkMetadata] = []
        if isinstance(metadata, dict):
            for cid in chunk_ids:
                m = metadata.get(cid)
                if m is None:
                    raise ValueError("Missing metadata for chunk_id '{0}'".format(cid))
                items.append(m if isinstance(m, ChunkMetadata) else ChunkMetadata.model_validate(m))
            return items
        if isinstance(metadata, list):
            if len(metadata) != len(chunk_ids):
                raise ValueError("metadata length must match chunk_ids length")
            for m in metadata:
                items.append(m if isinstance(m, ChunkMetadata) else ChunkMetadata.model_validate(m))
            return items
        raise TypeError("metadata must be Dict[str, ChunkMetadata] or List[ChunkMetadata]")

    # ── Document metadata & FK helpers ──────────────────────────────────

    def upsert_document(
        self,
        doc_id: str,
        filename: str,
        mime_type: str,
        size_bytes: int,
        sha256_hash: str,
        storage_key: str,
        status: str = "indexed",
        chunk_count: int = 0,
        allowed_roles: Optional[List[str]] = None,
        uploaded_by: Optional[str] = None,
    ) -> str:
        db_doc_id = to_uuid(doc_id)
        roles = list(allowed_roles or self._default_roles)
        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor(row_factory=dict_row) as cur:
                    self._set_tenant(cur)
                    cur.execute(
                        """
                        INSERT INTO documents (
                            doc_id, tenant_id, filename, mime_type, size_bytes,
                            sha256_hash, storage_key, allowed_roles, status,
                            chunk_count, uploaded_by
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (tenant_id, sha256_hash) DO UPDATE SET
                            filename = EXCLUDED.filename,
                            mime_type = EXCLUDED.mime_type,
                            size_bytes = EXCLUDED.size_bytes,
                            storage_key = EXCLUDED.storage_key,
                            allowed_roles = EXCLUDED.allowed_roles,
                            status = EXCLUDED.status,
                            chunk_count = EXCLUDED.chunk_count,
                            updated_at = now()
                        RETURNING doc_id::text AS doc_id
                        """,
                        (
                            db_doc_id,
                            self._tenant_id,
                            filename,
                            mime_type,
                            int(size_bytes),
                            sha256_hash,
                            storage_key,
                            roles,
                            status,
                            int(chunk_count),
                            uploaded_by,
                        ),
                    )
                    row = cur.fetchone()
                    return str(row["doc_id"])

    def find_document_by_hash(self, sha256_hash: str) -> Optional[Dict[str, Any]]:
        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor(row_factory=dict_row) as cur:
                    self._set_tenant(cur)
                    cur.execute(
                        """
                        SELECT doc_id::text AS doc_id, filename, storage_key,
                               size_bytes, chunk_count, status, sha256_hash,
                               created_at
                        FROM documents
                        WHERE tenant_id = %s AND sha256_hash = %s
                        LIMIT 1
                        """,
                        (self._tenant_id, sha256_hash),
                    )
                    return cur.fetchone()

    def list_documents(self) -> List[Dict[str, Any]]:
        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor(row_factory=dict_row) as cur:
                    self._set_tenant(cur)
                    cur.execute(
                        """
                        SELECT doc_id::text AS doc_id, filename, mime_type,
                               size_bytes, sha256_hash, storage_key, status,
                               chunk_count, created_at
                        FROM documents
                        WHERE tenant_id = %s
                        ORDER BY created_at DESC
                        """,
                        (self._tenant_id,),
                    )
                    return list(cur.fetchall())

    def delete_document(self, doc_id: str) -> Optional[str]:
        """Delete document (cascades chunks) and return its storage_key if found."""
        db_doc_id = to_uuid(doc_id)
        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor(row_factory=dict_row) as cur:
                    self._set_tenant(cur)
                    cur.execute(
                        """
                        DELETE FROM documents
                        WHERE tenant_id = %s AND doc_id = %s
                        RETURNING storage_key
                        """,
                        (self._tenant_id, db_doc_id),
                    )
                    row = cur.fetchone()
                    self._vec_cache.clear()
                    return str(row["storage_key"]) if row else None

    def get_all_chunk_rows(self, doc_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor(row_factory=dict_row) as cur:
                    self._set_tenant(cur)
                    if doc_id is not None:
                        cur.execute(
                            """
                            SELECT c.chunk_id::text AS chunk_id, c.doc_id::text AS doc_id,
                                   d.filename AS doc_filename, c.chunk_index AS position,
                                   c.page_num, c.token_count, c.section_title,
                                   c.content AS text
                            FROM chunks c
                            JOIN documents d ON d.doc_id = c.doc_id
                            WHERE c.tenant_id = %s AND c.doc_id = %s
                            ORDER BY c.chunk_index ASC
                            """,
                            (self._tenant_id, to_uuid(doc_id)),
                        )
                    else:
                        cur.execute(
                            """
                            SELECT c.chunk_id::text AS chunk_id, c.doc_id::text AS doc_id,
                                   d.filename AS doc_filename, c.chunk_index AS position,
                                   c.page_num, c.token_count, c.section_title,
                                   c.content AS text
                            FROM chunks c
                            JOIN documents d ON d.doc_id = c.doc_id
                            WHERE c.tenant_id = %s
                            ORDER BY d.created_at ASC, c.chunk_index ASC
                            """,
                            (self._tenant_id,),
                        )
                    return list(cur.fetchall())

    # ── VectorStore protocol (non-destructive upsert on build_index) ────

    def build_index(
        self,
        embeddings: np.ndarray,
        chunk_ids: List[str],
        metadata: MetadataArg = None,
    ) -> None:
        """Upsert vectors without wiping other persisted tenant documents."""
        if not chunk_ids:
            return
        self.add_vectors(embeddings, chunk_ids, metadata=metadata)

    def rebuild_index(
        self,
        embeddings: np.ndarray,
        chunk_ids: List[str],
        metadata: MetadataArg = None,
    ) -> None:
        self.build_index(embeddings, chunk_ids, metadata=metadata)

    def add_vectors(
        self,
        embeddings: np.ndarray,
        chunk_ids: List[str],
        metadata: MetadataArg = None,
        allowed_roles: Optional[List[str]] = None,
    ) -> None:
        if not chunk_ids:
            return
        arr = _l2_normalize(embeddings)
        if arr.shape[1] != self.dimension:
            raise ValueError(
                "embeddings dimension {0} != store dimension {1}".format(
                    arr.shape[1], self.dimension
                )
            )
        if arr.shape[0] != len(chunk_ids):
            raise ValueError("embeddings count must match chunk_ids length")

        meta_list = self._resolve_metadata_list(metadata, list(chunk_ids))
        roles = list(allowed_roles or self._default_roles)
        rows: List[Tuple[Any, ...]] = []
        for i, cid in enumerate(chunk_ids):
            m = meta_list[i]
            if not m.doc_id:
                raise ValueError("Missing doc_id in metadata for chunk '{0}'".format(cid))
            db_cid = to_uuid(cid)
            db_did = to_uuid(m.doc_id)
            vec = arr[i]
            self._vec_cache[db_cid] = vec.copy()
            rows.append(
                (
                    db_cid,
                    db_did,
                    self._tenant_id,
                    int(m.chunk_index),
                    m.page,
                    m.section,
                    m.text,
                    int(m.token_count),
                    roles,
                    Vector(vec.tolist()),
                )
            )

        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    self._set_tenant(cur)
                    cur.executemany(
                        """
                        INSERT INTO chunks (
                            chunk_id, doc_id, tenant_id, chunk_index, page_num,
                            section_title, content, token_count, allowed_roles, embedding
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (doc_id, chunk_index) DO UPDATE SET
                            page_num = EXCLUDED.page_num,
                            section_title = EXCLUDED.section_title,
                            content = EXCLUDED.content,
                            token_count = EXCLUDED.token_count,
                            allowed_roles = EXCLUDED.allowed_roles,
                            embedding = EXCLUDED.embedding
                        """,
                        rows,
                    )

    def remove_vectors(self, chunk_ids: List[str]) -> None:
        if not chunk_ids:
            return
        db_ids = [to_uuid(cid) for cid in chunk_ids]
        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    self._set_tenant(cur)
                    cur.execute(
                        "DELETE FROM chunks WHERE tenant_id = %s AND chunk_id = ANY(%s::uuid[])",
                        (self._tenant_id, db_ids),
                    )
        for cid in db_ids:
            self._vec_cache.pop(cid, None)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 20,
        allowed_roles: Optional[List[str]] = None,
    ) -> List[VectorMatch]:
        if top_k is None or int(top_k) <= 0:
            return []
        q = np.asarray(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[1] != self.dimension:
            raise ValueError(
                "query dimension {0} != store dimension {1}".format(q.shape[1], self.dimension)
            )
        q_vec = Vector(_l2_normalize(q)[0].tolist())
        roles = list(allowed_roles or self._default_roles)

        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor(row_factory=dict_row) as cur:
                    self._set_tenant(cur)
                    cur.execute(
                        """
                        SELECT c.chunk_id::text AS chunk_id,
                               c.doc_id::text AS doc_id,
                               d.filename AS doc_filename,
                               c.chunk_index,
                               c.page_num,
                               c.token_count,
                               c.section_title,
                               c.content,
                               c.embedding,
                               (1.0 - (c.embedding <=> %s))::double precision AS score
                        FROM chunks c
                        JOIN documents d ON d.doc_id = c.doc_id
                        WHERE c.tenant_id = %s
                          AND c.allowed_roles && %s::text[]
                        ORDER BY c.embedding <=> %s ASC
                        LIMIT %s
                        """,
                        (q_vec, self._tenant_id, roles, q_vec, int(top_k)),
                    )
                    rows = cur.fetchall()

        results: List[VectorMatch] = []
        for pos, row in enumerate(rows):
            cid = str(row["chunk_id"])
            self._vec_cache[cid] = np.asarray(row["embedding"], dtype=np.float32)
            meta = ChunkMetadata(
                chunk_id=cid,
                doc_id=str(row["doc_id"]),
                doc_filename=str(row["doc_filename"] or ""),
                chunk_index=int(row["chunk_index"]),
                page=row["page_num"],
                token_count=int(row["token_count"]),
                section=row["section_title"],
                text=str(row["content"] or ""),
            )
            results.append(
                VectorMatch(
                    chunk_id=cid,
                    score=float(row["score"]),
                    metadata=meta,
                    position=pos,
                )
            )
        return results

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        top_k: int = 20,
        candidate_k: int = 50,
        allowed_roles: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Call Neon's hybrid_search_chunks SQL function (FTS + vector + RRF)."""
        q = np.asarray(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        q_vec = Vector(_l2_normalize(q)[0].tolist())
        roles = list(allowed_roles or self._default_roles)

        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor(row_factory=dict_row) as cur:
                    self._set_tenant(cur)
                    cur.execute(
                        """
                        SELECT chunk_id::text AS chunk_id, doc_id::text AS doc_id,
                               page_num, section_title, content, token_count,
                               lexical_score, cosine_dist, rrf_score
                        FROM hybrid_search_chunks(%s::uuid, %s::text[], %s, %s, %s, %s)
                        """,
                        (
                            self._tenant_id,
                            roles,
                            str(query_text or ""),
                            q_vec,
                            int(candidate_k),
                            int(top_k),
                        ),
                    )
                    return list(cur.fetchall())

    def _fetch_vectors(self, db_ids: Sequence[str]) -> Dict[str, np.ndarray]:
        missing = [cid for cid in db_ids if cid not in self._vec_cache]
        if missing:
            with self._pool.connection() as conn:
                with conn.transaction():
                    with conn.cursor(row_factory=dict_row) as cur:
                        self._set_tenant(cur)
                        cur.execute(
                            """
                            SELECT chunk_id::text AS chunk_id, embedding
                            FROM chunks
                            WHERE tenant_id = %s AND chunk_id = ANY(%s::uuid[])
                            """,
                            (self._tenant_id, missing),
                        )
                        for row in cur.fetchall():
                            self._vec_cache[str(row["chunk_id"])] = np.asarray(
                                row["embedding"], dtype=np.float32
                            )
        return {cid: self._vec_cache[cid] for cid in db_ids if cid in self._vec_cache}

    def get_vector(self, chunk_id: str) -> Optional[np.ndarray]:
        db_id = to_uuid(chunk_id)
        found = self._fetch_vectors([db_id])
        vec = found.get(db_id)
        return vec.copy() if vec is not None else None

    def get_vectors(self, chunk_ids: List[str]) -> np.ndarray:
        if not chunk_ids:
            return np.zeros((0, self.dimension), dtype=np.float32)
        db_ids = [to_uuid(cid) for cid in chunk_ids]
        found = self._fetch_vectors(db_ids)
        out = np.empty((len(db_ids), self.dimension), dtype=np.float32)
        for i, db_id in enumerate(db_ids):
            if db_id not in found:
                raise KeyError(chunk_ids[i])
            out[i] = found[db_id]
        return out

    def pairwise_similarity(self, a: str, b: str) -> float:
        da, db = to_uuid(a), to_uuid(b)
        found = self._fetch_vectors([da, db])
        va, vb = found.get(da), found.get(db)
        if va is None or vb is None:
            return 0.0
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))

    def save_index(self, path: Optional[Path] = None) -> None:
        return None  # Postgres persists immediately on write.

    def load_index(self, path: Optional[Path] = None) -> bool:
        try:
            _ = self.index_size
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to reach pgvector store: %s", exc)
            return False

    def clear(self) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    self._set_tenant(cur)
                    cur.execute("DELETE FROM chunks WHERE tenant_id = %s", (self._tenant_id,))
        self._vec_cache.clear()

    @property
    def index_size(self) -> int:
        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    self._set_tenant(cur)
                    cur.execute(
                        "SELECT COUNT(*) FROM chunks WHERE tenant_id = %s",
                        (self._tenant_id,),
                    )
                    row = cur.fetchone()
                    return int(row[0]) if row else 0


def _assert_vector_store(store: "PgVectorStore") -> VectorStore:  # pragma: no cover
    return store