"""
Document-loading orchestrator.

``DocumentManager`` drives the full ingestion pipeline:

    file on disk  →  text extraction  →  chunking  →  in-memory store

It persists lightweight metadata to ``data/processed/document_store.json``
and provides helpers for duplicate detection, batch loading, and retrieval.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from app.ingestion.chunker import Chunk, TextChunker
from app.ingestion.text_extractor import ExtractedDocument, get_extractor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic data models
# ---------------------------------------------------------------------------

class DocumentInfo(BaseModel):
    """Lightweight metadata about an indexed document."""
    doc_id: str
    filename: str
    num_pages: int
    num_chunks: int
    upload_time: str  # ISO-8601 timestamp string
    file_hash: str


class DocumentStore(BaseModel):
    """Serialisable container for all document metadata."""
    documents: Dict[str, DocumentInfo] = Field(default_factory=dict)
    total_chunks: int = 0


# ---------------------------------------------------------------------------
# DocumentManager
# ---------------------------------------------------------------------------

class DocumentManager:
    """Orchestrate ingestion: extraction → chunking → storage.

    Parameters
    ----------
    data_dir : Union[str, Path]
        Root directory for persisted artefacts.  Document metadata is stored
        at ``<data_dir>/processed/document_store.json``.
    chunk_size : int
        Token budget per chunk (default **512**).
    chunk_overlap : int
        Token overlap between consecutive chunks (default **64**).
    """

    def __init__(
        self,
        data_dir: Union[str, Path] = "data",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> None:
        self._data_dir = Path(data_dir)
        self._store_path = self._data_dir / "processed" / "document_store.json"
        # Extracted chunks persisted alongside document_store.json.
        self._chunks_path = self._data_dir / "processed" / "chunks.json"
        self._chunker = TextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # In-memory caches -------------------------------------------------
        self._store: DocumentStore = self._load_store()
        self._chunks: Dict[str, List[Chunk]] = self._load_chunks()  # doc_id -> chunks
        self._hash_index: Dict[str, str] = {
            info.file_hash: doc_id
            for doc_id, info in self._store.documents.items()
        }

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _load_store(self) -> DocumentStore:
        """Load persisted metadata, returning an empty store on failure."""
        if self._store_path.exists():
            try:
                raw = self._store_path.read_text(encoding="utf-8")
                return DocumentStore.model_validate_json(raw)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load document store – starting fresh: %s", exc)
        return DocumentStore()

    def _save_store(self) -> None:
        """Persist the current ``DocumentStore`` to disk."""
        self._store_path.parent.mkdir(parents=True, exist_ok=True)
        self._store_path.write_text(
            self._store.model_dump_json(indent=2),
            encoding="utf-8",
        )

    def _load_chunks(self) -> Dict[str, List[Chunk]]:
        """Load persisted chunks; corrupt/missing file → warn + empty."""
        if not self._chunks_path.exists():
            return {}
        try:
            raw = self._chunks_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("chunks.json top-level must be an object")
            result: Dict[str, List[Chunk]] = {}
            for doc_id, chunk_list in data.items():
                result[doc_id] = [Chunk.model_validate(c) for c in chunk_list]
            return result
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to load chunks file '%s' – starting empty: %s",
                self._chunks_path, exc,
            )
            return {}

    def _save_chunks(self) -> None:
        """Persist all in-memory chunks to ``<data_dir>/processed/chunks.json``."""
        self._chunks_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            doc_id: [chunk.model_dump() for chunk in chunks]
            for doc_id, chunks in self._chunks.items()
        }
        self._chunks_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # Hashing
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_file_hash(file_path: Path) -> str:
        """Return the SHA-256 hex digest of *file_path*."""
        h = hashlib.sha256()
        with open(file_path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 16), b""):
                h.update(block)
        return h.hexdigest()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_duplicate(self, file_path: Union[str, Path]) -> bool:
        """Return ``True`` when a file with the same SHA-256 hash is already indexed."""
        path = Path(file_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        file_hash = self._compute_file_hash(path)
        return file_hash in self._hash_index

    def load_document(
        self,
        file_path: Union[str, Path],
        timings: Optional[Dict[str, float]] = None,
    ) -> DocumentInfo:
        """Ingest a single document: extract → chunk → store.

        Raises ``ValueError`` if the file has already been indexed.  Returns
        the ``DocumentInfo`` for the newly ingested document.

        When *timings* is a dict, it is filled with the measured ingestion
        stage durations in milliseconds: ``parse_ms`` (text extraction),
        ``chunk_ms`` (chunking) and ``persist_ms`` (store + chunk persistence).
        The default ``None`` keeps the behaviour and return type unchanged.
        """
        path = Path(file_path).resolve()
        file_hash = self._compute_file_hash(path)

        if file_hash in self._hash_index:
            existing_id = self._hash_index[file_hash]
            raise ValueError(
                f"Duplicate document – '{path.name}' matches already-indexed "
                f"doc_id '{existing_id}'"
            )

        # Extract -----------------------------------------------------------
        extract_started = time.perf_counter()
        extractor = get_extractor(path)
        extracted: ExtractedDocument = extractor.extract(path)
        parse_ms = (time.perf_counter() - extract_started) * 1000.0

        # Chunk -------------------------------------------------------------
        chunk_started = time.perf_counter()
        chunks: List[Chunk] = self._chunker.chunk_document(extracted)
        chunk_ms = (time.perf_counter() - chunk_started) * 1000.0

        # Build metadata ----------------------------------------------------
        now = datetime.now(timezone.utc).isoformat()
        doc_info = DocumentInfo(
            doc_id=extracted.doc_id,
            filename=extracted.filename,
            num_pages=extracted.total_pages,
            num_chunks=len(chunks),
            upload_time=now,
            file_hash=file_hash,
        )

        # Store -------------------------------------------------------------
        self._store.documents[extracted.doc_id] = doc_info
        self._store.total_chunks += len(chunks)
        self._chunks[extracted.doc_id] = chunks
        self._hash_index[file_hash] = extracted.doc_id

        persist_started = time.perf_counter()
        self._save_store()
        self._save_chunks()
        persist_ms = (time.perf_counter() - persist_started) * 1000.0

        if isinstance(timings, dict):
            timings["parse_ms"] = float(parse_ms)
            timings["chunk_ms"] = float(chunk_ms)
            timings["persist_ms"] = float(persist_ms)

        logger.info(
            "Loaded '%s' → %d pages, %d chunks (doc_id=%s)",
            path.name,
            extracted.total_pages,
            len(chunks),
            extracted.doc_id,
        )
        return doc_info

    def load_multiple(self, file_paths: List[Union[str, Path]]) -> List[DocumentInfo]:
        """Ingest multiple documents, skipping duplicates with a warning.

        Returns a list of ``DocumentInfo`` for every *successfully* loaded
        document (duplicates and failures are logged but not raised).
        """
        results: List[DocumentInfo] = []
        for fp in file_paths:
            try:
                info = self.load_document(fp)
                results.append(info)
            except ValueError as exc:
                logger.warning("Skipping duplicate: %s", exc)
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to load '%s': %s", fp, exc)
        return results

    def get_document_info(self) -> List[DocumentInfo]:
        """Return metadata for all currently indexed documents."""
        return list(self._store.documents.values())

    def remove_document(self, doc_id: str) -> None:
        """Remove a document and its chunks from the store.

        Raises ``KeyError`` if *doc_id* is not found.
        """
        if doc_id not in self._store.documents:
            raise KeyError(f"Unknown doc_id: '{doc_id}'")

        info = self._store.documents.pop(doc_id)
        self._store.total_chunks -= info.num_chunks

        # Remove from in-memory chunk cache.
        self._chunks.pop(doc_id, None)

        # Remove from hash index.
        self._hash_index.pop(info.file_hash, None)

        self._save_store()
        self._save_chunks()
        logger.info("Removed document '%s' (doc_id=%s)", info.filename, doc_id)

    def get_all_chunks(self) -> List[Chunk]:
        """Return every chunk across all loaded documents."""
        all_chunks: List[Chunk] = []
        for doc_chunks in self._chunks.values():
            all_chunks.extend(doc_chunks)
        return all_chunks

    def get_chunks_for_document(self, doc_id: str) -> List[Chunk]:
        """Return chunks for a specific document.

        Raises ``KeyError`` if the document is not loaded.
        """
        if doc_id not in self._chunks:
            raise KeyError(
                f"No chunks in memory for doc_id '{doc_id}'. "
                "The document may need to be re-ingested."
            )
        return list(self._chunks[doc_id])

    @property
    def total_documents(self) -> int:
        """Number of indexed documents."""
        return len(self._store.documents)

    @property
    def total_chunks(self) -> int:
        """Total number of chunks across all documents."""
        return self._store.total_chunks
