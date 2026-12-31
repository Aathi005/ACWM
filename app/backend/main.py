"""
ACWM FastAPI Backend
Main application entry point for the API server.
"""
from __future__ import annotations

import hashlib
import mimetypes
import os
import shutil
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is on path
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.backend.services.corpus_index import compute_corpus_fingerprint
from app.backend.services.telemetry import (
    PipelineTelemetry,
    corpus_token_stats,
    embedding_dimension_label,
    index_footprint_mb,
    index_vector_count,
)
from app.backend.services.upload_validation import (
    ALLOWED_UPLOAD_EXTENSIONS,
    sanitize_filename,
    validate_upload_extension,
)
from app.generation.llm_interface import get_llm_provider
from app.baselines.base import provider_name
from app.baselines.registry import (
    DEFAULT_METHODS,
    get_baseline,
    is_supported_method,
)
from app.backend.schemas.api_schemas import (
    DocumentUploadResponse,
    DocumentListResponse,
    DocumentRemoveResponse,
    DocumentChunksResponse,
    ChunkInfo,
    IndexRebuildResponse,
    QueryRequest,
    QueryResponse,
    QueryAnalysisResponse,
    BudgetEstimateResponse,
    CompressionInfo,
    PassageInfo,
    BenchmarkRequest,
    BenchmarkResponse,
    MethodMetrics,
    SettingsUpdate,
    SettingsResponse,
    HealthResponse,
    StatsResponse,
    DocumentInfo,
)
from app.utils.logging_utils import get_logger

logger = get_logger(__name__)

# ── Global State (lazy init) ────────────────────────────────────
_state: Dict = {}


def _get_config():
    if "config" not in _state:
        from app.utils.config import get_settings
        _state["config"] = get_settings()
    return _state["config"]


def _get_doc_manager():
    if "doc_manager" not in _state:
        cfg = _get_config()
        if str(getattr(cfg, "vector_store_type", "faiss")).lower() == "pgvector":
            from app.ingestion.pg_document_manager import PgDocumentManager
            from app.vector_store.pgvector_store import PgVectorStore

            if "pg_store" not in _state:
                _state["pg_store"] = PgVectorStore(
                    dsn=cfg.database_url,
                    tenant_id=cfg.default_tenant_id,
                    dimension=cfg.embedding_dimension,
                )
            s3_store = None
            if str(getattr(cfg, "storage_backend", "local")).lower() == "s3":
                if "s3_store" not in _state:
                    from app.storage.s3_store import create_s3_store_from_settings

                    _state["s3_store"] = create_s3_store_from_settings(cfg)
                s3_store = _state["s3_store"]
            _state["doc_manager"] = PgDocumentManager(
                pg_store=_state["pg_store"],
                s3_store=s3_store,
                tenant_id=cfg.default_tenant_id,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
            )
        else:
            from app.ingestion.document_loader import DocumentManager

            _state["doc_manager"] = DocumentManager(
                data_dir=str(cfg.resolved_processed_path.parent),
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
            )
    return _state["doc_manager"]


def _get_pipeline():
    if "pipeline" not in _state:
        from app.acwm.pipeline import ACWMPipeline
        cfg = _get_config()
        _state["pipeline"] = ACWMPipeline(cfg)
    return _state["pipeline"]


def _get_chunks_lookup() -> dict:
    """Build a lookup dict of chunk_id -> chunk data."""
    dm = _get_doc_manager()
    chunks = dm.get_all_chunks()
    return {c.chunk_id: c for c in chunks}


def _invalidate_index() -> None:
    """Forget the cached corpus fingerprint so the next check rebuilds."""
    _state.pop("index_fingerprint", None)


def _ensure_index_built(force: bool = False) -> str:
    """Ensure the retrieval index matches the current corpus.

    Returns the corpus fingerprint.  When the fingerprint is unchanged and the
    pipeline is already initialized, ``initialize_retrieval`` is *not* called
    again (the reuse is counted in ``_state["index_reuses"]``).
    """
    pipeline = _get_pipeline()
    dm = _get_doc_manager()
    chunks = dm.get_all_chunks()
    fingerprint = compute_corpus_fingerprint(
        dm.get_document_info(), chunks, _get_config()
    )

    if (
        not force
        and _state.get("index_fingerprint") == fingerprint
        and getattr(pipeline, "is_initialized", False)
    ):
        _state["index_reuses"] = _state.get("index_reuses", 0) + 1
        return fingerprint

    pipeline.initialize_retrieval(chunks)
    _state["index_fingerprint"] = fingerprint
    _state["index_builds"] = _state.get("index_builds", 0) + 1
    return fingerprint


def _get_embedding_fallback(cfg: Any) -> bool:
    """Return whether the active embedding backend is the hash fallback."""
    pipeline = _state.get("pipeline")
    if pipeline is not None:
        service = getattr(pipeline, "embedding_service", None)
        if service is not None and hasattr(service, "is_fallback"):
            try:
                return bool(service.is_fallback)
            except Exception:  # noqa: BLE001 - fall through to cached probe
                logger.warning("Could not read embedding fallback state.")

    if "embedding_fallback" not in _state:
        try:
            from app.embeddings.embedding_service import EmbeddingService

            service = EmbeddingService(model_name=cfg.embedding_model)
            _state["embedding_fallback"] = bool(service.is_fallback)
        except Exception as exc:  # noqa: BLE001 - never crash /health
            logger.warning("Embedding fallback probe failed: %s", type(exc).__name__)
            _state["embedding_fallback"] = True
    return bool(_state["embedding_fallback"])


def _parse_cors_origins() -> List[str]:
    """Parse ``cfg.cors_allow_origins`` (CSV) with a safe default."""
    defaults = ["http://localhost:8501", "http://127.0.0.1:8501"]
    try:
        cfg = _get_config()
        raw = getattr(cfg, "cors_allow_origins", "")
    except Exception:  # noqa: BLE001 - import-time safety
        logger.warning("Could not read CORS origins; using defaults.")
        return defaults
    origins = [item.strip() for item in str(raw or "").split(",") if item.strip()]
    return origins or defaults


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the data directories on startup without ever crashing the app."""
    try:
        cfg = _get_config()
        dirs = [
            cfg.resolved_documents_path,
            cfg.resolved_qasper_path,
            cfg.resolved_processed_path,
            cfg.resolved_vector_store_path,
            cfg.resolved_experiments_path / "results",
            cfg.resolved_experiments_path / "logs",
        ]
        for directory in dirs:
            Path(directory).mkdir(parents=True, exist_ok=True)
    except Exception as exc:  # noqa: BLE001 - startup must not crash
        logger.warning("Could not create data directories at startup: %s", type(exc).__name__)
    yield


# ── App Setup ────────────────────────────────────────────────────
app = FastAPI(
    title="ACWM - Adaptive Context-Window Manager",
    description=(
        "API for the Adaptive Context-Window Manager framework. "
        "Implements query-aware context budget estimation, hybrid relevance scoring, "
        "MMR diversity selection, and conditional extractive compression for RAG pipelines."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

_cors_origins = _parse_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials="*" not in _cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ───────────────────────────────────────────────────────
def _resolve_llm_model(cfg: Any) -> str:
    """Return the exact model name configured for the active LLM provider."""
    provider = str(getattr(cfg, "llm_provider", "") or "").strip().lower()
    if provider == "google":
        return str(getattr(cfg, "google_model", "") or "gemini-1.5-flash")
    if provider == "openai":
        return str(getattr(cfg, "openai_model", "") or "gpt-4o-mini")
    if provider == "local":
        return str(getattr(cfg, "local_llm_model", "") or "llama3")
    if provider == "mock":
        return "deterministic-mock"
    return ""


def _vector_store_details(cfg: Any) -> Tuple[str, str]:
    """Return ``(index_type, distance_metric)`` for the active vector store."""
    store_type = str(getattr(cfg, "vector_store_type", "") or "").strip().lower()
    if store_type == "faiss":
        return "IndexFlatIP", "cosine"
    if store_type == "pgvector":
        return "HNSW", "cosine"
    return "", ""


# ── Telemetry (shared by /health and /stats) ───────────────────────
def _get_telemetry() -> PipelineTelemetry:
    """Return the session tracker, creating it on first use.

    It lives in ``_state`` on purpose: clearing ``_state`` (tests, a fresh
    process) restores the cold-start telemetry.
    """
    tracker = _state.get("telemetry")
    if not isinstance(tracker, PipelineTelemetry):
        tracker = PipelineTelemetry()
        _state["telemetry"] = tracker
    return tracker


def _active_vector_store() -> Any:
    """The live vector store, only when the pipeline is already initialized."""
    pipeline = _state.get("pipeline")
    retriever = getattr(pipeline, "vector_retriever", None) if pipeline is not None else None
    return getattr(retriever, "store", None)


def _indexed_corpus() -> Tuple[List[Any], int, List[Any]]:
    """Return ``(documents, total_chunks, chunks)`` for the indexed corpus."""
    dm = _get_doc_manager()
    docs = dm.get_document_info()
    total_chunks = sum(
        d.get("num_chunks", 0) if isinstance(d, dict) else getattr(d, "num_chunks", 0)
        for d in docs
    )
    try:
        chunks = dm.get_all_chunks()
    except Exception:  # noqa: BLE001 - telemetry must never break a response
        logger.warning("Could not read indexed chunks for telemetry.")
        chunks = []
    return docs, _as_int(total_chunks, 0), chunks


def _telemetry_fields(
    cfg: Any, chunks: List[Any], total_chunks: int
) -> Dict[str, Any]:
    """Corpus/index + pipeline telemetry fields shared by both endpoints."""
    total_tokens, avg_chunk_tokens = corpus_token_stats(chunks, total_chunks)
    store = _active_vector_store()
    fields: Dict[str, Any] = {
        "embedding_dim": embedding_dimension_label(
            store, getattr(cfg, "embedding_dimension", 0)
        ),
        "total_indexed_tokens": int(total_tokens),
        "avg_chunk_tokens": float(avg_chunk_tokens),
        "index_size_mb": float(index_footprint_mb(store)),
    }
    try:
        fields.update(_get_telemetry().snapshot())
    except Exception:  # noqa: BLE001 - neutral values instead of a crash
        logger.warning("Could not read pipeline telemetry.")
        fields.update({
            "pipeline_runs": 0,
            "avg_retrieval_latency_ms": None,
            "compression_trigger_rate": None,
            "mean_budget_utilization": None,
        })
    return fields


def _stats_payload(cfg: Any) -> Dict[str, Any]:
    """Full ``/stats`` payload; ``/health`` reuses every field in it."""
    docs, total_chunks, chunks = _indexed_corpus()
    payload: Dict[str, Any] = {
        "documents_indexed": len(docs),
        "total_chunks": int(total_chunks),
    }
    payload.update(_telemetry_fields(cfg, chunks, total_chunks))
    return payload


def _record_pipeline_run(result: Any) -> None:
    """Track one successful ACWM run; telemetry never breaks ``/query``."""
    try:
        _get_telemetry().record_result(result)
    except Exception:  # noqa: BLE001 - a metrics failure must not fail a query
        logger.warning("Could not record pipeline telemetry.")


@app.get("/health", response_model=HealthResponse)
async def health():
    cfg = _get_config()
    stats_payload = _stats_payload(cfg)

    llm_available = False
    try:
        provider = get_llm_provider(cfg)
        llm_available = bool(provider.is_available())
    except Exception:  # noqa: BLE001 - availability must never crash /health
        logger.warning("Could not determine LLM provider availability.")

    vector_store_index, vector_store_metric = _vector_store_details(cfg)

    return HealthResponse(
        status="healthy",
        version="1.0.0",
        llm_provider=cfg.llm_provider,
        llm_model=_resolve_llm_model(cfg),
        llm_available=llm_available,
        embedding_model=cfg.embedding_model,
        vector_store=cfg.vector_store_type,
        vector_store_index=vector_store_index,
        vector_store_metric=vector_store_metric,
        embedding_fallback=_get_embedding_fallback(cfg),
        **stats_payload,
    )


@app.get("/stats", response_model=StatsResponse)
async def stats():
    """Corpus/index statistics plus session ACWM pipeline telemetry."""
    return StatsResponse(**_stats_payload(_get_config()))


# ── Document Management ─────────────────────────────────────────
def _resolve_destination(docs_dir: Path, safe_name: str, content: bytes) -> Path:
    """Return a non-colliding destination path for *safe_name*."""
    dest = docs_dir / safe_name
    if not dest.exists():
        return dest

    stem = Path(safe_name).stem
    suffix = Path(safe_name).suffix
    digest = hashlib.sha256(content).hexdigest()[:8]
    candidate = docs_dir / "{stem}-{digest}{suffix}".format(
        stem=stem, digest=digest, suffix=suffix
    )
    counter = 1
    while candidate.exists():
        candidate = docs_dir / "{stem}-{digest}-{counter}{suffix}".format(
            stem=stem, digest=digest, counter=counter, suffix=suffix
        )
        counter += 1
    return candidate


def _file_type_label(filename: Any) -> str:
    """Upper-case file extension without the dot (e.g. ``"PDF"``); ``""`` if none."""
    try:
        suffix = Path(str(filename or "")).suffix
    except Exception:  # noqa: BLE001 - never fail a listing
        return ""
    return suffix.lstrip(".").upper()


def _document_size_bytes(docs_dir: Any, filename: Any) -> Optional[int]:
    """Measured on-disk size of an indexed raw file (``None`` if unreadable).

    Only regular files whose resolved parent is the documents directory are
    stat'ed; no filesystem path is ever returned to a caller.
    """
    name = str(filename or "")
    if not name:
        return None
    try:
        root = Path(docs_dir).resolve()
        candidate = Path(docs_dir, name)
        if not candidate.is_file():
            return None
        resolved = candidate.resolve()
    except (OSError, ValueError):
        return None
    if resolved.parent != root:
        return None
    try:
        return int(resolved.stat().st_size)
    except OSError:
        return None


def _chunk_token_total(chunks: Any) -> int:
    """Sum positive ``token_count`` values over *chunks* (never raises)."""
    try:
        iterable = list(chunks or [])
    except TypeError:
        return 0
    total = 0
    for chunk in iterable:
        token_count = _as_int(_as_field(chunk, "token_count", 0), 0)
        if token_count > 0:
            total += token_count
    return total


@app.post("/documents/upload", response_model=List[DocumentUploadResponse])
async def upload_documents(files: List[UploadFile] = File(...)):
    cfg = _get_config()
    dm = _get_doc_manager()
    docs_dir = Path(cfg.resolved_documents_path)
    docs_dir.mkdir(parents=True, exist_ok=True)
    limit = int(cfg.max_upload_size_mb) * 1024 * 1024
    results = []
    pending_stage_timings: List[Tuple[DocumentUploadResponse, Dict[str, float]]] = []
    any_success = False

    for upload_file in files:
        original_name = upload_file.filename or ""

        # Extension is validated before anything touches the filesystem.
        try:
            validate_upload_extension(original_name)
        except ValueError:
            ext = Path(str(original_name)).suffix.lower() or "<none>"
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type '{ext}'. Allowed: {allowed}.".format(
                    ext=ext, allowed=", ".join(ALLOWED_UPLOAD_EXTENSIONS)
                ),
            )

        content = await upload_file.read(limit + 1)
        if len(content) > limit:
            raise HTTPException(
                status_code=413,
                detail="File exceeds the {mb} MB upload limit.".format(
                    mb=cfg.max_upload_size_mb
                ),
            )
        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty: no content to index.",
            )

        safe_name = sanitize_filename(original_name)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=Path(safe_name).suffix
            ) as tmp:
                tmp.write(content)
                tmp_path = tmp.name

            if dm.is_duplicate(tmp_path):
                results.append(DocumentUploadResponse(
                    doc_id="",
                    filename=safe_name,
                    num_pages=0,
                    num_chunks=0,
                    message="Duplicate: {name} already indexed.".format(name=safe_name),
                ))
                continue

            ingest_timings: Dict[str, float] = {}
            if (
                str(getattr(cfg, "vector_store_type", "faiss")).lower() == "pgvector"
                and str(getattr(cfg, "storage_backend", "local")).lower() == "s3"
            ):
                mime_type = (
                    upload_file.content_type
                    or mimetypes.guess_type(safe_name)[0]
                    or "application/octet-stream"
                )
                doc_info = dm.load_document(
                    tmp_path,
                    timings=ingest_timings,
                    filename=safe_name,
                    content=content,
                    mime_type=mime_type,
                )
            else:
                dest = _resolve_destination(docs_dir, safe_name, content)
                shutil.copy2(tmp_path, str(dest))
                doc_info = dm.load_document(str(dest), timings=ingest_timings)
            any_success = True

            doc_chunks: List[Any] = []
            try:
                doc_chunks = list(dm.get_chunks_for_document(doc_info.doc_id) or [])
            except Exception:  # noqa: BLE001 - telemetry must not fail ingestion
                logger.warning("Could not read chunks for upload telemetry.")
                doc_chunks = []
            total_tokens = _chunk_token_total(doc_chunks)
            denominator = len(doc_chunks) if doc_chunks else _as_int(
                getattr(doc_info, "num_chunks", 0), 0
            )
            avg_chunk_tokens = (
                float(total_tokens) / float(denominator) if denominator > 0 else 0.0
            )

            entry = DocumentUploadResponse(
                doc_id=doc_info.doc_id,
                filename=doc_info.filename,
                num_pages=doc_info.num_pages,
                num_chunks=doc_info.num_chunks,
                message=(
                    "Successfully indexed {name}: {pages} pages, {chunks} chunks."
                ).format(
                    name=doc_info.filename,
                    pages=doc_info.num_pages,
                    chunks=doc_info.num_chunks,
                ),
                total_tokens=int(total_tokens),
                avg_chunk_tokens=float(avg_chunk_tokens),
                size_bytes=len(content),
                file_type=_file_type_label(
                    getattr(doc_info, "filename", "") or safe_name
                ),
            )
            results.append(entry)
            pending_stage_timings.append((entry, ingest_timings))
        except Exception:  # noqa: BLE001 - per-file failure stays generic
            logger.exception("Failed to process uploaded file '%s'.", safe_name)
            results.append(DocumentUploadResponse(
                doc_id="",
                filename=safe_name,
                num_pages=0,
                num_chunks=0,
                message="Error processing {name}: document could not be indexed.".format(
                    name=safe_name
                ),
            ))
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    logger.warning("Could not delete temporary upload file.")

    if any_success:
        _invalidate_index()
        index_rebuilt = False
        index_build_ms = 0.0
        pipeline_index_timings: Dict[str, Any] = {}
        try:
            build_started = time.perf_counter()
            _ensure_index_built()
            index_build_ms = (time.perf_counter() - build_started) * 1000.0
            index_rebuilt = True
            pipeline = _state.get("pipeline")
            raw_timings = getattr(pipeline, "index_timings", None)
            if isinstance(raw_timings, dict):
                pipeline_index_timings = raw_timings
        except Exception:  # noqa: BLE001 - ingestion already succeeded
            logger.exception("Index rebuild after upload failed.")

        if index_rebuilt:
            for entry, ingest_timings in pending_stage_timings:
                entry.index_rebuilt = True
                entry.stage_timings = {
                    "parse_ms": _as_float(ingest_timings.get("parse_ms", 0.0), 0.0),
                    "chunk_ms": _as_float(ingest_timings.get("chunk_ms", 0.0), 0.0),
                    "embed_ms": _as_float(
                        pipeline_index_timings.get("embed_ms", 0.0), 0.0
                    ),
                    "faiss_upsert_ms": _as_float(
                        pipeline_index_timings.get("faiss_upsert_ms", 0.0), 0.0
                    ),
                    "index_build_ms": _as_float(index_build_ms, 0.0),
                }

    return results


@app.get("/documents", response_model=DocumentListResponse)
async def list_documents():
    cfg = _get_config()
    dm = _get_doc_manager()
    docs = dm.get_document_info()
    try:
        all_chunks = list(dm.get_all_chunks() or [])
    except Exception:  # noqa: BLE001 - telemetry must never break a listing
        logger.warning("Could not read indexed chunks for document telemetry.")
        all_chunks = []

    chunks_by_doc: Dict[str, List[Any]] = {}
    for chunk in all_chunks:
        chunk_doc_id = _as_field(chunk, "doc_id", "")
        if chunk_doc_id is None:
            continue
        chunks_by_doc.setdefault(str(chunk_doc_id), []).append(chunk)

    docs_dir = cfg.resolved_documents_path
    doc_list = []
    total_chunks = 0
    for d in docs:
        if isinstance(d, dict):
            di = DocumentInfo(**d)
        else:
            di = DocumentInfo(
                doc_id=d.doc_id,
                filename=d.filename,
                num_pages=d.num_pages,
                num_chunks=d.num_chunks,
                upload_time=d.upload_time,
            )
        doc_chunks = chunks_by_doc.get(str(di.doc_id), [])
        doc_tokens = _chunk_token_total(doc_chunks)
        denominator = len(doc_chunks) if doc_chunks else _as_int(di.num_chunks, 0)
        avg_chunk_tokens = (
            float(doc_tokens) / float(denominator) if denominator > 0 else 0.0
        )
        di.total_tokens = int(doc_tokens)
        di.avg_chunk_tokens = float(avg_chunk_tokens)
        persisted_size = (
            d.get("size_bytes")
            if isinstance(d, dict)
            else getattr(d, "size_bytes", None)
        )
        di.size_bytes = (
            persisted_size
            if persisted_size is not None
            else _document_size_bytes(docs_dir, di.filename)
        )
        di.file_type = _file_type_label(di.filename)
        doc_list.append(di)
        total_chunks += di.num_chunks

    store = _active_vector_store()
    total_tokens, _avg = corpus_token_stats(all_chunks, total_chunks)
    embedding_dim = embedding_dimension_label(
        store, getattr(cfg, "embedding_dimension", 0)
    )

    return DocumentListResponse(
        documents=doc_list,
        total_documents=len(doc_list),
        total_chunks=total_chunks,
        total_indexed_tokens=int(total_tokens),
        index_vectors=int(index_vector_count(store)),
        embedding_dim=str(embedding_dim),
        index_size_mb=float(index_footprint_mb(store)),
    )


@app.get("/documents/{doc_id}/chunks", response_model=DocumentChunksResponse)
async def document_chunks(doc_id: str):
    dm = _get_doc_manager()
    info = None
    for candidate in dm.get_document_info():
        candidate_id = (
            candidate.get("doc_id")
            if isinstance(candidate, dict)
            else getattr(candidate, "doc_id", None)
        )
        if candidate_id == doc_id:
            info = candidate
            break

    try:
        chunks = dm.get_chunks_for_document(doc_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown document id.")
    except Exception:  # noqa: BLE001
        logger.exception("Failed to read chunks for doc_id '%s'.", doc_id)
        raise HTTPException(status_code=500, detail="Could not read document chunks.")

    if info is None:
        raise HTTPException(status_code=404, detail="Unknown document id.")

    filename = (
        info.get("filename")
        if isinstance(info, dict)
        else getattr(info, "filename", "")
    )

    def _field(chunk: Any, name: str, default: Any = None) -> Any:
        if isinstance(chunk, dict):
            return chunk.get(name, default)
        return getattr(chunk, name, default)

    chunk_infos = [
        ChunkInfo(
            chunk_id=str(_field(chunk, "chunk_id", "") or ""),
            doc_id=str(_field(chunk, "doc_id", doc_id) or doc_id),
            doc_filename=str(_field(chunk, "doc_filename", filename) or filename),
            text=str(_field(chunk, "text", "") or ""),
            page_num=_field(chunk, "page_num", None),
            position=int(_field(chunk, "position", 0) or 0),
            token_count=int(_field(chunk, "token_count", 0) or 0),
        )
        for chunk in chunks
    ]

    return DocumentChunksResponse(
        doc_id=doc_id,
        filename=str(filename or ""),
        num_chunks=len(chunk_infos),
        chunks=chunk_infos,
    )


@app.delete("/documents/{doc_id}", response_model=DocumentRemoveResponse)
async def remove_document(doc_id: str):
    dm = _get_doc_manager()
    cfg = _get_config()

    try:
        info = None
        for candidate in dm.get_document_info():
            candidate_id = (
                candidate.get("doc_id")
                if isinstance(candidate, dict)
                else getattr(candidate, "doc_id", None)
            )
            if candidate_id == doc_id:
                info = candidate
                break
        dm.remove_document(doc_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown document id.")
    except Exception:  # noqa: BLE001
        logger.exception("Failed to remove document '%s'.", doc_id)
        raise HTTPException(status_code=500, detail="Could not remove the document.")

    if str(getattr(cfg, "storage_backend", "local")).lower() != "s3" and info is not None:
        filename = (
            info.get("filename")
            if isinstance(info, dict)
            else getattr(info, "filename", "")
        )
        if filename:
            raw_path = Path(cfg.resolved_documents_path, filename)
            try:
                if (
                    raw_path.resolve().parent
                    == Path(cfg.resolved_documents_path).resolve()
                    and raw_path.exists()
                ):
                    raw_path.unlink()
            except OSError:
                logger.warning("Could not delete raw file for doc_id '%s'.", doc_id)

    _invalidate_index()
    try:
        _ensure_index_built()
    except Exception:  # noqa: BLE001 - removal already succeeded
        logger.exception("Index rebuild after document removal failed.")

    return DocumentRemoveResponse(
        doc_id=doc_id, message="Document {doc_id} removed.".format(doc_id=doc_id)
    )


@app.post("/documents/rebuild-index", response_model=IndexRebuildResponse)
async def rebuild_index():
    try:
        # Clear pipeline state to force a full rebuild.
        _state.pop("pipeline", None)
        _invalidate_index()
        _ensure_index_built(force=True)

        dm = _get_doc_manager()
        docs = dm.get_document_info()
        total_chunks = sum(
            d.get("num_chunks", 0) if isinstance(d, dict) else d.num_chunks
            for d in docs
        )
        return IndexRebuildResponse(
            message="Index rebuilt successfully.",
            documents_indexed=len(docs),
            total_chunks=total_chunks,
        )
    except Exception:  # noqa: BLE001
        logger.exception("Index rebuild failed.")
        raise HTTPException(status_code=500, detail="Index rebuild failed.")


# ── Query / ACWM Pipeline ───────────────────────────────────────
_QUERY_DEFAULT_METHOD = "acwm"
_SUPPORTED_METHODS_TEXT = ", ".join(DEFAULT_METHODS)

#: Neutral, explicitly "unavailable" values used only when the display-only
#: Stage-1/2 helpers raise. Never a fabricated confidence or budget.
_NEUTRAL_ANALYSIS = {
    "query_type": "unavailable",
    "complexity_score": 0.0,
    "evidence_requirement": "unavailable",
    "estimated_passages": 0,
    "confidence": 0.0,
}
_NEUTRAL_BUDGET = {
    "budget_tokens": 0,
    "budget_min": 0,
    "budget_max": 0,
    "adjustment": 0.0,
    "reason": "unavailable",
}

#: Baselines that expose their own retrieval ranking as ``candidates``.
_RETRIEVAL_CANDIDATE_METHODS = ("reranked", "fixed_compression")

#: Baselines that apply hybrid re-ranking (Stage 4) of the candidate pool.
_HYBRID_RANKED_METHODS = ("reranked", "fixed_compression")


# -- small coercion helpers (never raise) -----------------------------------
def _as_field(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an object attribute or a mapping."""
    if obj is None:
        return default
    try:
        value = getattr(obj, name, None)
    except Exception:  # noqa: BLE001 - exotic objects must not break a response
        value = None
    if value is not None:
        return value
    if isinstance(obj, dict):
        return obj.get(name, default)
    return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _optional_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# -- method validation ------------------------------------------------------
def _normalize_method_name(method: Any) -> str:
    """Lower-case/strip a method name (``""`` when it is unusable)."""
    try:
        return str(method or "").strip().lower()
    except Exception:  # noqa: BLE001 - never fail on a weird payload
        return ""


def _normalize_query_method(method: Any) -> str:
    """``str(request.method or "acwm").strip().lower()``."""
    return _normalize_method_name(method) or _QUERY_DEFAULT_METHOD


def _unsupported_method(method: str) -> HTTPException:
    """``422`` for an unknown method name (no internals in the message)."""
    return HTTPException(
        status_code=422,
        detail="Unsupported method '{method}'. Supported methods: {supported}.".format(
            method=method, supported=_SUPPORTED_METHODS_TEXT
        ),
    )


# -- Stage-1/2 display helpers (baselines do not use these stages) ----------
def _query_analysis_response(analysis: Any) -> QueryAnalysisResponse:
    """Map a ``QueryAnalysis`` (or neutral mapping) onto the API schema."""
    query_type = _as_field(analysis, "query_type", _NEUTRAL_ANALYSIS["query_type"])
    return QueryAnalysisResponse(
        query_type=str(getattr(query_type, "value", query_type)),
        complexity_score=_as_float(_as_field(analysis, "complexity_score", 0.0), 0.0),
        evidence_requirement=str(
            _as_field(analysis, "evidence_requirement", "unavailable")
        ),
        estimated_passages=_as_int(_as_field(analysis, "estimated_passages", 0), 0),
        confidence=_as_float(_as_field(analysis, "confidence", 0.0), 0.0),
    )


def _budget_estimate_response(budget: Any) -> BudgetEstimateResponse:
    """Map a ``BudgetEstimate`` (or neutral mapping) onto the API schema."""
    return BudgetEstimateResponse(
        budget_tokens=_as_int(_as_field(budget, "budget_tokens", 0), 0),
        budget_min=_as_int(_as_field(budget, "budget_min", 0), 0),
        budget_max=_as_int(_as_field(budget, "budget_max", 0), 0),
        adjustment=_as_float(_as_field(budget, "adjustment", 0.0), 0.0),
        reason=str(_as_field(budget, "reason", "unavailable")),
    )


def _mirrored_fallback_analysis() -> Any:
    """The pipeline's documented neutral analysis fallback, else neutral values."""
    try:
        from app.acwm.pipeline import _fallback_analysis

        return _fallback_analysis()
    except Exception:  # noqa: BLE001 - documented neutral values are enough
        return dict(_NEUTRAL_ANALYSIS)


def _mirrored_fallback_budget(pipeline: Any) -> Any:
    """The pipeline's documented minimum-budget fallback, else neutral values."""
    settings = getattr(pipeline, "settings", None)
    try:
        from app.acwm.pipeline import _fallback_budget

        if settings is not None:
            return _fallback_budget(settings)
    except Exception:  # noqa: BLE001 - documented neutral values are enough
        pass
    return dict(_NEUTRAL_BUDGET)


def _display_analysis_and_budget(
    pipeline: Any, query: str
) -> Tuple[QueryAnalysisResponse, BudgetEstimateResponse, Dict[str, bool]]:
    """Stage-1/2 values for **display only** (baselines never use them).

    The third element records whether each stage actually produced a value, so
    the response can state ``query_analysis_available`` honestly instead of
    implying the baseline ran an adaptive budget it does not implement.
    """
    analysis: Any = None
    analysis_ok = False
    analyzer = getattr(pipeline, "query_analyzer", None)
    if analyzer is not None and callable(getattr(analyzer, "analyze", None)):
        try:
            analysis = analyzer.analyze(query)
            analysis_ok = analysis is not None
        except Exception:  # noqa: BLE001 - display-only, never fail the request
            logger.warning("Display-only query analysis failed.")
            analysis = None

    budget: Any = None
    budget_ok = False
    estimator = getattr(pipeline, "budget_estimator", None)
    if (
        analysis_ok
        and estimator is not None
        and callable(getattr(estimator, "estimate", None))
    ):
        try:
            budget = estimator.estimate(analysis, query=query)
            budget_ok = budget is not None
        except Exception:  # noqa: BLE001 - display-only
            logger.warning("Display-only budget estimation failed.")
            budget = None

    if analysis is None:
        analysis = _mirrored_fallback_analysis()
    if budget is None:
        budget = _mirrored_fallback_budget(pipeline)

    return (
        _query_analysis_response(analysis),
        _budget_estimate_response(budget),
        {"analysis": bool(analysis_ok), "budget": bool(budget_ok)},
    )


# -- passage / assembly helpers --------------------------------------------
def _passage_info(passage: Any) -> PassageInfo:
    """Map a ``ScoredPassage``-like object onto the API ``PassageInfo``."""
    return PassageInfo(
        chunk_id=str(_as_field(passage, "chunk_id", "") or ""),
        text=str(_as_field(passage, "text", "") or "")[:300],
        doc_filename=str(_as_field(passage, "doc_filename", "") or ""),
        page_num=_optional_int(_as_field(passage, "page_num", None)),
        hybrid_score=_optional_float(_as_field(passage, "hybrid_score", None)),
        semantic_score=_optional_float(_as_field(passage, "semantic_sim", None)),
        lexical_score=_optional_float(_as_field(passage, "lexical_rel", None)),
        informativeness=_optional_float(_as_field(passage, "informativeness", None)),
        mmr_score=_optional_float(_as_field(passage, "mmr_score", None)),
        redundancy_penalty=_optional_float(
            _as_field(passage, "redundancy_penalty", None)
        ),
        selection_rank=_optional_int(_as_field(passage, "selection_rank", None)),
        doc_id=str(_as_field(passage, "doc_id", "") or ""),
        position=_as_int(_as_field(passage, "position", 0), 0),
        token_count=_as_int(_as_field(passage, "token_count", 0), 0),
    )


def _assembled_parts(
    container: Any, ids_attribute: str
) -> Tuple[List[str], List[PassageInfo]]:
    """Document-order ids + passage infos from an assembled-context container.

    ``ids_attribute`` is ``"original_order"`` for ``AssembledContext`` and
    ``"passage_ids"`` for ``BaselineResult``. The ids always mirror the
    returned passage order, so ``ids[i] == passages[i].chunk_id``.
    """
    passages = list(_as_field(container, "passages", None) or [])
    infos = [_passage_info(passage) for passage in passages]
    ids = [str(pid) for pid in (_as_field(container, ids_attribute, None) or [])]
    if not ids or len(ids) != len(infos):
        ids = [info.chunk_id for info in infos]
    return ids, infos


def _retrieval_candidates(
    result: Any, chunks_lookup: Dict[str, Any]
) -> List[PassageInfo]:
    """Expose a baseline's own retrieval ranking as ``candidates``.

    Only values the baseline actually produced are used: the chunk text comes
    from the corpus and the score from ``retrieved_scores``. Chunks missing from
    the corpus are dropped rather than filled in.
    """
    retrieved_ids = [str(cid) for cid in (getattr(result, "retrieved_ids", None) or [])]
    scores = getattr(result, "retrieved_scores", None) or {}
    candidates: List[PassageInfo] = []
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        chunk = chunks_lookup.get(chunk_id)
        if chunk is None:
            continue
        candidates.append(
            PassageInfo(
                chunk_id=chunk_id,
                text=str(_as_field(chunk, "text", "") or "")[:300],
                doc_filename=str(_as_field(chunk, "doc_filename", "") or ""),
                page_num=_optional_int(_as_field(chunk, "page_num", None)),
                hybrid_score=_optional_float(scores.get(chunk_id)),
                selection_rank=rank,
                doc_id=str(_as_field(chunk, "doc_id", "") or ""),
                position=_as_int(_as_field(chunk, "position", 0), 0),
                token_count=_as_int(_as_field(chunk, "token_count", 0), 0),
            )
        )
    return candidates


def _baseline_compression(method: str, result: Any) -> CompressionInfo:
    """Compression info for a baseline.

    Defaults describe "no compression happened": the context tokens are both the
    original and compressed count, ratio 1.0, no retained/removed sentences.
    ``fixed_compression`` reports its own measured values when it published them
    in ``result.metadata``; nothing is invented.
    """
    context_tokens = _as_int(getattr(result, "context_tokens", 0))
    raw_metadata = getattr(result, "metadata", None)
    metadata = raw_metadata if isinstance(raw_metadata, dict) else {}

    was_compressed = False
    original_tokens = context_tokens
    compressed_tokens = context_tokens
    ratio = 1.0

    if method == "fixed_compression":
        if "compressed" in metadata:
            was_compressed = bool(metadata.get("compressed"))
        if "original_tokens" in metadata:
            original_tokens = _as_int(metadata.get("original_tokens"), original_tokens)
        if "compressed_tokens" in metadata:
            compressed_tokens = _as_int(
                metadata.get("compressed_tokens"), compressed_tokens
            )
        if "compression_ratio" in metadata:
            ratio = _as_float(metadata.get("compression_ratio"), ratio)

    return CompressionInfo(
        was_compressed=was_compressed,
        original_tokens=original_tokens,
        compressed_tokens=compressed_tokens,
        compression_ratio=ratio,
        retained_sentences=0,
        removed_count=0,
    )


# -- response builders ------------------------------------------------------
def _acwm_query_response(result: Any) -> QueryResponse:
    """Build the ``/query`` response for a full ACWM pipeline run."""
    candidates: List[PassageInfo] = []
    if getattr(result, "scored_passages", None):
        for i, sp in enumerate(result.scored_passages):
            candidates.append(PassageInfo(
                chunk_id=sp.chunk_id,
                text=sp.text[:300],
                doc_filename=sp.doc_filename,
                page_num=sp.page_num,
                hybrid_score=getattr(sp, "hybrid_score", None),
                semantic_score=getattr(sp, "semantic_sim", None),
                lexical_score=getattr(sp, "lexical_rel", None),
                informativeness=getattr(sp, "informativeness", None),
                selection_rank=i + 1,
                doc_id=str(getattr(sp, "doc_id", "") or ""),
                position=_as_int(getattr(sp, "position", 0), 0),
                token_count=_as_int(getattr(sp, "token_count", 0), 0),
            ))

    selected: List[PassageInfo] = []
    selection = getattr(result, "selection_result", None)
    if selection is not None and getattr(selection, "selected_passages", None):
        mmr_scores = getattr(selection, "mmr_scores", None) or {}
        penalties = getattr(selection, "redundancy_penalties", None) or {}
        for i, sp in enumerate(selection.selected_passages):
            selected.append(PassageInfo(
                chunk_id=sp.chunk_id,
                text=sp.text[:300],
                doc_filename=sp.doc_filename,
                page_num=sp.page_num,
                hybrid_score=getattr(sp, "hybrid_score", None),
                mmr_score=mmr_scores.get(sp.chunk_id, None) if mmr_scores else None,
                redundancy_penalty=penalties.get(sp.chunk_id, None) if penalties else None,
                selection_rank=i + 1,
                doc_id=str(getattr(sp, "doc_id", "") or ""),
                position=_as_int(getattr(sp, "position", 0), 0),
                token_count=_as_int(getattr(sp, "token_count", 0), 0),
            ))

    compression_result = getattr(result, "compression_result", None)
    compression = CompressionInfo(
        was_compressed=bool(getattr(compression_result, "was_compressed", False)),
        original_tokens=_as_int(getattr(compression_result, "original_tokens", 0)),
        compressed_tokens=_as_int(getattr(compression_result, "compressed_tokens", 0)),
        compression_ratio=_as_float(
            getattr(compression_result, "compression_ratio", 1.0), 1.0
        ),
        retained_sentences=len(
            getattr(compression_result, "retained_sentences", None) or []
        ),
        removed_count=_as_int(getattr(compression_result, "removed_count", 0)),
    )

    analysis = result.query_analysis
    qa_resp = QueryAnalysisResponse(
        query_type=(
            analysis.query_type.value
            if hasattr(analysis.query_type, "value")
            else str(analysis.query_type)
        ),
        complexity_score=analysis.complexity_score,
        evidence_requirement=analysis.evidence_requirement,
        estimated_passages=analysis.estimated_passages,
        confidence=analysis.confidence,
    )

    budget = result.budget_estimate
    be_resp = BudgetEstimateResponse(
        budget_tokens=budget.budget_tokens,
        budget_min=budget.budget_min,
        budget_max=budget.budget_max,
        adjustment=budget.adjustment,
        reason=budget.reason,
    )

    assembled = getattr(result, "assembled_context", None)
    assembled_ids, assembled_passages = _assembled_parts(assembled, "original_order")

    answer_text: Optional[str] = None
    sources: List[Dict[str, Any]] = []
    is_mock = False
    answer = getattr(result, "answer", None)
    if answer is not None:
        raw_text = getattr(answer, "answer", None)
        answer_text = None if raw_text is None else str(raw_text)
        raw_sources = getattr(answer, "sources", None)
        if isinstance(raw_sources, list):
            sources = raw_sources
        is_mock = bool(getattr(answer, "is_mock", False))

    metadata = dict(getattr(result, "metadata", None) or {})
    metadata["method"] = "acwm"

    return QueryResponse(
        query=str(getattr(result, "query", "") or ""),
        query_analysis=qa_resp,
        budget_estimate=be_resp,
        candidates=candidates,
        selected_passages=selected,
        compression=compression,
        context_text=str(getattr(assembled, "context_text", "") or "")[:2000],
        context_tokens=_as_int(getattr(assembled, "total_tokens", 0)),
        answer=answer_text,
        sources=sources,
        is_mock=is_mock,
        timing=dict(getattr(result, "timing", None) or {}),
        metadata=metadata,
        method="acwm",
        assembled_passage_ids=assembled_ids,
        assembled_passages=assembled_passages,
    )


def _baseline_query_response(
    method: str,
    result: Any,
    chunks_lookup: Dict[str, Any],
    pipeline: Any,
) -> QueryResponse:
    """Build the ``/query`` response for one evaluation baseline."""
    selected = [
        _passage_info(passage)
        for passage in (getattr(result, "passages", None) or [])
    ]

    candidates: List[PassageInfo] = []
    if method in _RETRIEVAL_CANDIDATE_METHODS:
        candidates = _retrieval_candidates(result, chunks_lookup)

    qa_resp, be_resp, availability = _display_analysis_and_budget(
        pipeline, str(getattr(result, "query", "") or "")
    )

    answer_text: Optional[str] = None
    sources: List[Dict[str, Any]] = []
    answer = getattr(result, "answer", None)
    if answer is not None:
        raw_text = getattr(answer, "answer", None)
        answer_text = None if raw_text is None else str(raw_text)
        raw_sources = getattr(answer, "sources", None)
        if isinstance(raw_sources, list):
            sources = raw_sources
        is_mock = bool(getattr(answer, "is_mock", False))
    else:
        is_mock = provider_name(getattr(pipeline, "provider", None)) == "mock"

    assembled_ids, assembled_passages = _assembled_parts(result, "passage_ids")
    latency_ms = _as_float(getattr(result, "latency_ms", 0.0), 0.0)

    metadata = dict(getattr(result, "metadata", None) or {})
    metadata.update({
        "method": method,
        # Honest provenance: these baselines do not implement Stages 2, 5 or 7.
        "method_uses_adaptive_budget": False,
        "method_uses_mmr": False,
        "method_uses_compression": method == "fixed_compression",
        "method_uses_hybrid_ranking": method in _HYBRID_RANKED_METHODS,
        "query_analysis_display_only": True,
        "query_analysis_available": bool(availability["analysis"]),
        "budget_estimate_available": bool(availability["budget"]),
    })

    return QueryResponse(
        query=str(getattr(result, "query", "") or ""),
        query_analysis=qa_resp,
        budget_estimate=be_resp,
        candidates=candidates,
        selected_passages=selected,
        compression=_baseline_compression(method, result),
        context_text=str(getattr(result, "context_text", "") or "")[:2000],
        context_tokens=_as_int(getattr(result, "context_tokens", 0)),
        answer=answer_text,
        sources=sources,
        is_mock=is_mock,
        timing={"method_total_ms": latency_ms / 1000.0},
        metadata=metadata,
        method=method,
        assembled_passage_ids=assembled_ids,
        assembled_passages=assembled_passages,
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    method = _normalize_query_method(request.method)
    if not is_supported_method(method):
        raise _unsupported_method(method)

    if method != "acwm" and (
        request.budget_override is not None
        or request.candidate_pool_size is not None
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                "budget_override and candidate_pool_size are only supported "
                "for method 'acwm'."
            ),
        )

    dm = _get_doc_manager()
    chunks = dm.get_all_chunks()
    if not chunks:
        raise HTTPException(status_code=400, detail="No documents indexed. Upload documents first.")

    chunks_lookup = {c.chunk_id: c for c in chunks}

    try:
        _ensure_index_built()
        pipeline = _get_pipeline()
        if method == "acwm":
            result = pipeline.run(
                query=request.query,
                chunks_lookup=chunks_lookup,
                skip_generation=request.skip_generation,
                budget_override=request.budget_override,
                candidate_pool_size=request.candidate_pool_size,
            )
        else:
            baseline = get_baseline(
                method,
                _get_config(),
                pipeline,
                provider=getattr(pipeline, "provider", None),
            )
            result = baseline.run(
                request.query,
                chunks_lookup,
                skip_generation=request.skip_generation,
            )
    except Exception:  # noqa: BLE001 - never leak internals
        logger.exception("Pipeline execution failed.")
        raise HTTPException(status_code=500, detail="Pipeline execution failed.")

    if method == "acwm":
        _record_pipeline_run(result)
        return _acwm_query_response(result)
    return _baseline_query_response(method, result, chunks_lookup, pipeline)


# ── Benchmark ────────────────────────────────────────────────────
def _resolve_benchmark_methods(methods: Optional[List[str]]) -> List[str]:
    """Normalise, validate and de-duplicate the requested benchmark methods."""
    raw = list(DEFAULT_METHODS) if methods is None else list(methods)
    resolved: List[str] = []
    for method in raw:
        key = _normalize_method_name(method)
        if not key or not is_supported_method(key):
            raise _unsupported_method(key)
        if key not in resolved:
            resolved.append(key)
    if not resolved:
        return list(DEFAULT_METHODS)
    return resolved


@app.post("/benchmark", response_model=BenchmarkResponse)
async def run_benchmark(request: BenchmarkRequest):
    """Run the evaluation harness on local data only.

    ``output_dir`` is always ``None``: this endpoint must never write artifacts.
    ``paper_reported`` is always empty — the response only ever contains metrics
    measured on this machine.
    """
    from app.evaluation.benchmark import run_benchmark as run_harness
    from app.evaluation.qasper import builtin_fixture, load_qasper_directory

    cfg = _get_config()
    methods = _resolve_benchmark_methods(request.methods)

    if request.use_builtin_fixture:
        samples, chunks = builtin_fixture()
        source = "builtin_fixture"
    else:
        chunks = _get_doc_manager().get_all_chunks()
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No documents indexed. Upload documents or request the "
                    "built-in fixture."
                ),
            )
        try:
            samples = load_qasper_directory(cfg.resolved_qasper_path)
        except Exception as exc:  # noqa: BLE001 - a missing fixture is a 400
            logger.warning(
                "Could not load the local QASPER fixture: %s", type(exc).__name__
            )
            samples = []
        if not samples:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No local QASPER-format fixture found under the configured "
                    "qasper_path. Add a local fixture or request the built-in "
                    "fixture."
                ),
            )
        source = "indexed_documents+qasper_fixture"

    samples = list(samples)[: int(request.num_samples)]

    provider = None
    try:
        provider = getattr(_get_pipeline(), "provider", None)
        run = run_harness(
            samples,
            chunks,
            methods=methods,
            settings=cfg,
            output_dir=None,
            seed=request.seed,
            provider=provider,
        )
    except ValueError:
        logger.warning("Benchmark request rejected (insufficient corpus or queries).")
        raise HTTPException(
            status_code=400,
            detail="Benchmark could not run: insufficient corpus or queries.",
        )
    except Exception:  # noqa: BLE001 - never leak internals
        logger.exception("Benchmark execution failed.")
        raise HTTPException(status_code=500, detail="Benchmark execution failed.")

    results: Dict[str, MethodMetrics] = {}
    for name, row in dict(getattr(run, "results", None) or {}).items():
        try:
            results[str(name)] = MethodMetrics(**dict(row))
        except Exception as exc:  # noqa: BLE001 - skip a malformed row, not a 500
            logger.warning(
                "Skipping malformed benchmark row for '%s': %s",
                name,
                type(exc).__name__,
            )

    metadata = dict(getattr(run, "metadata", None) or {})
    metadata["dataset_split"] = request.dataset_split
    metadata["source"] = source

    comparison = dict(getattr(run, "comparison", None) or {})
    comparison["dataset_split"] = request.dataset_split
    comparison["results_note"] = (
        "All values are measured on this run; no paper-reported numbers are included."
    )

    return BenchmarkResponse(
        results=results,
        num_queries=_as_int(getattr(run, "num_queries", 0), 0),
        paper_reported={},
        comparison=comparison,
        metadata=metadata,
        embedding_fallback=bool(metadata.get("embedding_fallback", False)),
        is_mock=bool(metadata.get("is_mock", False)),
    )


# ── Settings ─────────────────────────────────────────────────────
@app.get("/settings", response_model=SettingsResponse)
async def get_settings():
    cfg = _get_config()
    llm_available = False
    try:
        provider = get_llm_provider(cfg)
        llm_available = bool(provider.is_available())
    except Exception:  # noqa: BLE001
        logger.warning("Could not determine LLM provider availability.")

    return SettingsResponse(
        embedding_model=cfg.embedding_model,
        llm_provider=cfg.llm_provider,
        candidate_pool_size=cfg.candidate_pool_size,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        budget_min=cfg.budget_min_tokens,
        budget_max=cfg.budget_max_tokens,
        alpha=cfg.alpha,
        beta=cfg.beta,
        gamma=cfg.gamma,
        mmr_lambda=cfg.mmr_lambda,
        llm_available=llm_available,
        vector_store_type=cfg.vector_store_type,
    )


_SETTINGS_VALIDATION_FIELDS = (
    "alpha",
    "beta",
    "gamma",
    "mmr_lambda",
    "budget_min_tokens",
    "budget_max_tokens",
    "chunk_size",
    "chunk_overlap",
    "llm_provider",
    "embedding_model",
)
_SUPPORTED_LLM_PROVIDERS = ("mock", "openai", "google", "local")


def _validate_settings_candidate(merged: Dict[str, Any]) -> None:
    """Validate merged settings values; raise ``HTTPException(422)`` on failure."""
    alpha = float(merged["alpha"])
    beta = float(merged["beta"])
    gamma = float(merged["gamma"])
    mmr_lambda = float(merged["mmr_lambda"])

    total = alpha + beta + gamma
    if abs(total - 1.0) > 1e-6:
        raise HTTPException(
            status_code=422,
            detail="alpha + beta + gamma must equal 1.0 (got {total:.6f})".format(
                total=total
            ),
        )

    for name, value in (
        ("alpha", alpha),
        ("beta", beta),
        ("gamma", gamma),
        ("mmr_lambda", mmr_lambda),
    ):
        if value < 0.0 or value > 1.0:
            raise HTTPException(
                status_code=422,
                detail="{name} must be between 0.0 and 1.0.".format(name=name),
            )

    budget_min = int(merged["budget_min_tokens"])
    budget_max = int(merged["budget_max_tokens"])
    if budget_min < 1:
        raise HTTPException(
            status_code=422, detail="budget_min_tokens must be >= 1."
        )
    if budget_max < budget_min:
        raise HTTPException(
            status_code=422,
            detail="budget_max_tokens must be >= budget_min_tokens.",
        )

    chunk_size = int(merged["chunk_size"])
    chunk_overlap = int(merged["chunk_overlap"])
    if chunk_size < 1:
        raise HTTPException(status_code=422, detail="chunk_size must be >= 1.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=422,
            detail="chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.",
        )

    provider = merged["llm_provider"]
    if not isinstance(provider, str) or provider not in _SUPPORTED_LLM_PROVIDERS:
        raise HTTPException(
            status_code=422,
            detail="llm_provider must be one of: mock, openai, google, local.",
        )

    embedding_model = merged["embedding_model"]
    if not isinstance(embedding_model, str) or not embedding_model.strip():
        raise HTTPException(
            status_code=422, detail="embedding_model must be a non-empty string."
        )


@app.put("/settings")
async def update_settings(settings: SettingsUpdate):
    cfg = _get_config()
    incoming = settings.model_dump(exclude_none=True)
    applied = {field: value for field, value in incoming.items() if hasattr(cfg, field)}

    merged = {
        field: applied.get(field, getattr(cfg, field))
        for field in _SETTINGS_VALIDATION_FIELDS
    }
    # Validate the full merged view *before* mutating anything.
    _validate_settings_candidate(merged)

    old_chunk_size = cfg.chunk_size
    old_chunk_overlap = cfg.chunk_overlap

    updated = {}
    for field, value in applied.items():
        setattr(cfg, field, value)
        updated[field] = value

    _state.pop("pipeline", None)
    _invalidate_index()
    _state.pop("embedding_fallback", None)

    chunking_changed = (
        ("chunk_size" in updated and updated["chunk_size"] != old_chunk_size)
        or ("chunk_overlap" in updated and updated["chunk_overlap"] != old_chunk_overlap)
    )
    if chunking_changed:
        _state.pop("doc_manager", None)

    return {"message": "Settings updated", "updated": updated}