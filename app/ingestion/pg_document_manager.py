"""Postgres + S3-backed DocumentManager for Phase 2 persistence (Python 3.9+)."""

import hashlib
import logging
import mimetypes
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from app.ingestion.chunker import Chunk, TextChunker
from app.ingestion.document_loader import DocumentInfo
from app.ingestion.text_extractor import get_extractor
from app.storage.s3_store import S3DocumentStore
from app.vector_store.pgvector_store import PgVectorStore, to_uuid

logger = logging.getLogger(__name__)


class PgDocumentInfo(DocumentInfo):
    """DocumentInfo plus persisted raw file size for S3-backed listings."""

    size_bytes: Optional[int] = None


class PgDocumentManager:
    """Drop-in replacement for DocumentManager backed by Neon Postgres + S3."""

    def __init__(
        self,
        pg_store: PgVectorStore,
        s3_store: Optional[S3DocumentStore] = None,
        tenant_id: str = "00000000-0000-0000-0000-000000000001",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> None:
        self._pg = pg_store
        self._s3 = s3_store
        self._tenant_id = to_uuid(tenant_id)
        self._chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        # Holds chunks between load_document() and _ensure_index_built() upsert.
        self._pending_chunks: Dict[str, List[Chunk]] = {}

    @staticmethod
    def _compute_file_hash(file_path: Path) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 16), b""):
                h.update(block)
        return h.hexdigest()

    @staticmethod
    def _row_to_chunk(row: Dict[str, Any]) -> Chunk:
        return Chunk(
            chunk_id=str(row["chunk_id"]),
            doc_id=str(row["doc_id"]),
            doc_filename=str(row.get("doc_filename") or ""),
            text=str(row.get("text") or ""),
            page_num=row.get("page_num"),
            position=int(row.get("position") or 0),
            token_count=int(row.get("token_count") or 0),
        )

    def is_duplicate(self, file_path: Union[str, Path]) -> bool:
        path = Path(file_path).resolve()
        if not path.exists():
            raise FileNotFoundError("File not found: {0}".format(path))
        return self._pg.find_document_by_hash(self._compute_file_hash(path)) is not None

    def load_document(
        self,
        file_path: Union[str, Path],
        timings: Optional[Dict[str, float]] = None,
        filename: Optional[str] = None,
        content: Optional[bytes] = None,
        mime_type: Optional[str] = None,
    ) -> PgDocumentInfo:
        path = Path(file_path).resolve()
        raw_bytes = content if content is not None else path.read_bytes()
        file_hash = hashlib.sha256(raw_bytes).hexdigest()

        existing = self._pg.find_document_by_hash(file_hash)
        if existing is not None:
            raise ValueError(
                "Duplicate document matches already-indexed doc_id '{0}'".format(
                    existing["doc_id"]
                )
            )

        display_name = filename or path.name

        extract_started = time.perf_counter()
        extractor = get_extractor(path)
        extracted = extractor.extract(path)
        extracted.filename = display_name
        parse_ms = (time.perf_counter() - extract_started) * 1000.0

        chunk_started = time.perf_counter()
        raw_chunks = self._chunker.chunk_document(extracted)
        chunk_ms = (time.perf_counter() - chunk_started) * 1000.0

        db_doc_id = to_uuid(extracted.doc_id)
        resolved_mime = (
            mime_type
            or mimetypes.guess_type(display_name)[0]
            or "application/octet-stream"
        )

        persist_started = time.perf_counter()
        s3_uploaded = False
        if self._s3 is not None:
            storage_key = S3DocumentStore.build_key(
                self._tenant_id, db_doc_id, display_name
            )
            self._s3.put_bytes(storage_key, raw_bytes, content_type=resolved_mime)
            s3_uploaded = True
        else:
            storage_key = display_name

        try:
            db_doc_id = self._pg.upsert_document(
                doc_id=db_doc_id,
                filename=display_name,
                mime_type=resolved_mime,
                size_bytes=len(raw_bytes),
                sha256_hash=file_hash,
                storage_key=storage_key,
                status="indexed",
                chunk_count=len(raw_chunks),
            )
        except Exception:
            if s3_uploaded and self._s3 is not None:
                try:
                    self._s3.delete(storage_key)
                except Exception:  # noqa: BLE001
                    logger.warning("Could not roll back S3 object '%s'.", storage_key)
            raise

        normalized_chunks = [
            Chunk(
                chunk_id=to_uuid(c.chunk_id),
                doc_id=db_doc_id,
                doc_filename=display_name,
                text=c.text,
                page_num=c.page_num,
                position=c.position,
                token_count=c.token_count,
            )
            for c in raw_chunks
        ]
        self._pending_chunks[db_doc_id] = normalized_chunks
        persist_ms = (time.perf_counter() - persist_started) * 1000.0

        if isinstance(timings, dict):
            timings["parse_ms"] = float(parse_ms)
            timings["chunk_ms"] = float(chunk_ms)
            timings["persist_ms"] = float(persist_ms)

        return PgDocumentInfo(
            doc_id=db_doc_id,
            filename=display_name,
            num_pages=int(extracted.total_pages or 0),
            num_chunks=len(normalized_chunks),
            upload_time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            file_hash=file_hash,
            size_bytes=len(raw_bytes),
        )

    def get_document_info(self) -> List[PgDocumentInfo]:
        docs = self._pg.list_documents()
        max_pages: Dict[str, int] = {}
        for chunk in self.get_all_chunks():
            if chunk.page_num is not None:
                prev = max_pages.get(chunk.doc_id, 0)
                if chunk.page_num > prev:
                    max_pages[chunk.doc_id] = int(chunk.page_num)

        results: List[PgDocumentInfo] = []
        for row in docs:
            doc_id = str(row["doc_id"])
            created = row.get("created_at")
            upload_time = (
                created.isoformat() if hasattr(created, "isoformat") else str(created or "")
            )
            results.append(
                PgDocumentInfo(
                    doc_id=doc_id,
                    filename=str(row.get("filename") or ""),
                    num_pages=max_pages.get(doc_id, 0),
                    num_chunks=int(row.get("chunk_count") or 0),
                    upload_time=upload_time,
                    file_hash=str(row.get("sha256_hash") or ""),
                    size_bytes=int(row["size_bytes"]) if row.get("size_bytes") is not None else None,
                )
            )
        return results

    def get_all_chunks(self) -> List[Chunk]:
        db_chunks = [self._row_to_chunk(r) for r in self._pg.get_all_chunk_rows()]
        db_doc_ids: Set[str] = {c.doc_id for c in db_chunks}
        for doc_id in list(self._pending_chunks.keys()):
            if doc_id in db_doc_ids:
                self._pending_chunks.pop(doc_id, None)
        for pending in self._pending_chunks.values():
            db_chunks.extend(pending)
        return db_chunks

    def get_chunks_for_document(self, doc_id: str) -> List[Chunk]:
        db_doc_id = to_uuid(doc_id)
        rows = self._pg.get_all_chunk_rows(doc_id=db_doc_id)
        if rows:
            self._pending_chunks.pop(db_doc_id, None)
            return [self._row_to_chunk(r) for r in rows]
        if db_doc_id in self._pending_chunks:
            return list(self._pending_chunks[db_doc_id])
        known = {str(d["doc_id"]) for d in self._pg.list_documents()}
        if db_doc_id not in known:
            raise KeyError("Unknown doc_id: '{0}'".format(doc_id))
        return []

    def remove_document(self, doc_id: str) -> None:
        db_doc_id = to_uuid(doc_id)
        self._pending_chunks.pop(db_doc_id, None)
        storage_key = self._pg.delete_document(db_doc_id)
        if storage_key is None:
            raise KeyError("Unknown doc_id: '{0}'".format(doc_id))
        if self._s3 is not None and storage_key.startswith("tenants/"):
            try:
                self._s3.delete(storage_key)
            except Exception:  # noqa: BLE001
                logger.warning("Could not delete S3 object '%s'.", storage_key)

    @property
    def total_documents(self) -> int:
        return len(self._pg.list_documents())

    @property
    def total_chunks(self) -> int:
        return len(self.get_all_chunks())