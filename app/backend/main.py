"""
ACWM FastAPI Backend
Main application entry point for the API server.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is on path
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.backend.services.corpus_index import compute_corpus_fingerprint
from app.backend.services.upload_validation import (
    ALLOWED_UPLOAD_EXTENSIONS,
    sanitize_filename,
    validate_upload_extension,
)
from app.generation.llm_interface import get_llm_provider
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
    SettingsUpdate,
    SettingsResponse,
    HealthResponse,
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
        from app.ingestion.document_loader import DocumentManager
        cfg = _get_config()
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
@app.get("/health", response_model=HealthResponse)
async def health():
    cfg = _get_config()
    dm = _get_doc_manager()
    docs = dm.get_document_info()
    total_chunks = sum(
        d.get("num_chunks", 0) if isinstance(d, dict) else d.num_chunks for d in docs
    )

    llm_available = False
    try:
        provider = get_llm_provider(cfg)
        llm_available = bool(provider.is_available())
    except Exception:  # noqa: BLE001 - availability must never crash /health
        logger.warning("Could not determine LLM provider availability.")

    return HealthResponse(
        status="healthy",
        version="1.0.0",
        llm_provider=cfg.llm_provider,
        llm_available=llm_available,
        documents_indexed=len(docs),
        total_chunks=total_chunks,
        embedding_model=cfg.embedding_model,
        vector_store=cfg.vector_store_type,
        embedding_fallback=_get_embedding_fallback(cfg),
    )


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


@app.post("/documents/upload", response_model=List[DocumentUploadResponse])
async def upload_documents(files: List[UploadFile] = File(...)):
    cfg = _get_config()
    dm = _get_doc_manager()
    docs_dir = Path(cfg.resolved_documents_path)
    docs_dir.mkdir(parents=True, exist_ok=True)
    limit = int(cfg.max_upload_size_mb) * 1024 * 1024
    results = []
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

            dest = _resolve_destination(docs_dir, safe_name, content)
            shutil.copy2(tmp_path, str(dest))

            doc_info = dm.load_document(str(dest))
            any_success = True
            results.append(DocumentUploadResponse(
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
            ))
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
        try:
            _ensure_index_built()
        except Exception:  # noqa: BLE001 - ingestion already succeeded
            logger.exception("Index rebuild after upload failed.")

    return results


@app.get("/documents", response_model=DocumentListResponse)
async def list_documents():
    dm = _get_doc_manager()
    docs = dm.get_document_info()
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
        doc_list.append(di)
        total_chunks += di.num_chunks

    return DocumentListResponse(
        documents=doc_list,
        total_documents=len(doc_list),
        total_chunks=total_chunks,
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

    if info is not None:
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
@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    dm = _get_doc_manager()
    chunks = dm.get_all_chunks()
    if not chunks:
        raise HTTPException(status_code=400, detail="No documents indexed. Upload documents first.")

    chunks_lookup = {c.chunk_id: c for c in chunks}

    try:
        _ensure_index_built()
        pipeline = _get_pipeline()
        result = pipeline.run(
            query=request.query,
            chunks_lookup=chunks_lookup,
            skip_generation=request.skip_generation,
        )
    except Exception:  # noqa: BLE001 - never leak internals
        logger.exception("Pipeline execution failed.")
        raise HTTPException(status_code=500, detail="Pipeline execution failed.")

    # Build response
    candidates = []
    if result.scored_passages:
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
            ))

    selected = []
    if result.selection_result and result.selection_result.selected_passages:
        for i, sp in enumerate(result.selection_result.selected_passages):
            mmr_s = result.selection_result.mmr_scores.get(sp.chunk_id, None) if result.selection_result.mmr_scores else None
            red_p = result.selection_result.redundancy_penalties.get(sp.chunk_id, None) if result.selection_result.redundancy_penalties else None
            selected.append(PassageInfo(
                chunk_id=sp.chunk_id,
                text=sp.text[:300],
                doc_filename=sp.doc_filename,
                page_num=sp.page_num,
                hybrid_score=getattr(sp, "hybrid_score", None),
                mmr_score=mmr_s,
                redundancy_penalty=red_p,
                selection_rank=i + 1,
            ))

    compression = CompressionInfo(
        was_compressed=result.compression_result.was_compressed if result.compression_result else False,
        original_tokens=result.compression_result.original_tokens if result.compression_result else 0,
        compressed_tokens=result.compression_result.compressed_tokens if result.compression_result else 0,
        compression_ratio=result.compression_result.compression_ratio if result.compression_result else 1.0,
        retained_sentences=len(result.compression_result.retained_sentences) if result.compression_result and result.compression_result.retained_sentences else 0,
        removed_count=result.compression_result.removed_count if result.compression_result else 0,
    )

    qa_resp = QueryAnalysisResponse(
        query_type=result.query_analysis.query_type.value if hasattr(result.query_analysis.query_type, 'value') else str(result.query_analysis.query_type),
        complexity_score=result.query_analysis.complexity_score,
        evidence_requirement=result.query_analysis.evidence_requirement,
        estimated_passages=result.query_analysis.estimated_passages,
        confidence=result.query_analysis.confidence,
    )

    be_resp = BudgetEstimateResponse(
        budget_tokens=result.budget_estimate.budget_tokens,
        budget_min=result.budget_estimate.budget_min,
        budget_max=result.budget_estimate.budget_max,
        adjustment=result.budget_estimate.adjustment,
        reason=result.budget_estimate.reason,
    )

    answer_text = None
    sources = []
    is_mock = False
    if result.answer:
        answer_text = result.answer.answer if hasattr(result.answer, 'answer') else str(result.answer)
        if hasattr(result.answer, 'sources'):
            sources = result.answer.sources
        if hasattr(result.answer, 'is_mock'):
            is_mock = result.answer.is_mock

    return QueryResponse(
        query=result.query,
        query_analysis=qa_resp,
        budget_estimate=be_resp,
        candidates=candidates,
        selected_passages=selected,
        compression=compression,
        context_text=result.assembled_context.context_text[:2000] if result.assembled_context else "",
        context_tokens=result.assembled_context.total_tokens if result.assembled_context else 0,
        answer=answer_text,
        sources=sources,
        is_mock=is_mock,
        timing=result.timing or {},
        metadata=result.metadata or {},
    )


# ── Benchmark ────────────────────────────────────────────────────
@app.post("/benchmark", response_model=BenchmarkResponse)
async def run_benchmark(request: BenchmarkRequest):
    """Benchmark endpoint placeholder.

    The evaluation harness lands in Phase 6.  This endpoint deliberately
    returns ``501 Not Implemented`` rather than fabricating metrics.
    """
    raise HTTPException(
        status_code=501,
        detail=(
            "Benchmark evaluation is not implemented yet; the evaluation harness "
            "lands in Phase 6. No synthetic metrics are produced."
        ),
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
