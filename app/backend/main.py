"""
ACWM FastAPI Backend
Main application entry point for the API server.
"""
from __future__ import annotations

import os
import sys
import time
import shutil
import hashlib
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Ensure project root is on path
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.backend.schemas.api_schemas import (
    DocumentUploadResponse,
    DocumentListResponse,
    DocumentRemoveResponse,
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
    DocumentInfo,
)

# ── App Setup ────────────────────────────────────────────────────
app = FastAPI(
    title="ACWM - Adaptive Context-Window Manager",
    description=(
        "API for the Adaptive Context-Window Manager framework. "
        "Implements query-aware context budget estimation, hybrid relevance scoring, "
        "MMR diversity selection, and conditional extractive compression for RAG pipelines."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
            processed_path=cfg.processed_path,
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


def _ensure_index_built():
    """Ensure retrieval index is built from current documents."""
    pipeline = _get_pipeline()
    dm = _get_doc_manager()
    chunks = dm.get_all_chunks()
    if chunks:
        pipeline.initialize_retrieval(chunks)


# ── Health ───────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
async def health():
    cfg = _get_config()
    dm = _get_doc_manager()
    docs = dm.get_document_info()
    total_chunks = sum(d.get("num_chunks", 0) if isinstance(d, dict) else d.num_chunks for d in docs)

    llm_available = False
    try:
        from app.generation.llm_interface import get_llm_provider
        provider = get_llm_provider(cfg)
        llm_available = provider.is_available()
    except Exception:
        pass

    return HealthResponse(
        status="healthy",
        version="1.0.0",
        llm_provider=cfg.llm_provider,
        llm_available=llm_available,
        documents_indexed=len(docs),
        total_chunks=total_chunks,
        embedding_model=cfg.embedding_model,
        vector_store=cfg.vector_store_type,
    )


# ── Document Management ─────────────────────────────────────────
@app.post("/documents/upload", response_model=List[DocumentUploadResponse])
async def upload_documents(files: List[UploadFile] = File(...)):
    dm = _get_doc_manager()
    results = []

    for upload_file in files:
        # Save to temp then process
        suffix = Path(upload_file.filename or "doc").suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await upload_file.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            # Check for duplicates
            if dm.is_duplicate(tmp_path):
                results.append(DocumentUploadResponse(
                    doc_id="",
                    filename=upload_file.filename or "unknown",
                    num_pages=0,
                    num_chunks=0,
                    message=f"Duplicate: {upload_file.filename} already indexed.",
                ))
                continue

            # Copy to documents dir
            cfg = _get_config()
            docs_dir = Path(cfg.documents_path)
            docs_dir.mkdir(parents=True, exist_ok=True)
            dest = docs_dir / (upload_file.filename or "document" + suffix)
            shutil.copy2(tmp_path, str(dest))

            # Process
            doc_info = dm.load_document(str(dest))
            results.append(DocumentUploadResponse(
                doc_id=doc_info.doc_id,
                filename=doc_info.filename,
                num_pages=doc_info.num_pages,
                num_chunks=doc_info.num_chunks,
                message=f"Successfully indexed {doc_info.filename}: {doc_info.num_pages} pages, {doc_info.num_chunks} chunks.",
            ))
        except Exception as e:
            results.append(DocumentUploadResponse(
                doc_id="",
                filename=upload_file.filename or "unknown",
                num_pages=0,
                num_chunks=0,
                message=f"Error processing {upload_file.filename}: {str(e)}",
            ))
        finally:
            os.unlink(tmp_path)

    # Rebuild retrieval index
    try:
        _ensure_index_built()
    except Exception:
        pass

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


@app.delete("/documents/{doc_id}", response_model=DocumentRemoveResponse)
async def remove_document(doc_id: str):
    dm = _get_doc_manager()
    try:
        dm.remove_document(doc_id)
        _ensure_index_built()
        return DocumentRemoveResponse(doc_id=doc_id, message=f"Document {doc_id} removed.")
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/documents/rebuild-index")
async def rebuild_index():
    try:
        # Clear pipeline state to force rebuild
        _state.pop("pipeline", None)
        _ensure_index_built()
        return {"message": "Index rebuilt successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Query / ACWM Pipeline ───────────────────────────────────────
@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    dm = _get_doc_manager()
    chunks = dm.get_all_chunks()
    if not chunks:
        raise HTTPException(status_code=400, detail="No documents indexed. Upload documents first.")

    _ensure_index_built()
    chunks_lookup = {c.chunk_id: c for c in chunks}

    pipeline = _get_pipeline()

    try:
        result = pipeline.run(
            query=request.query,
            chunks_lookup=chunks_lookup,
            skip_generation=request.skip_generation,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")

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


# ── Settings ─────────────────────────────────────────────────────
@app.get("/settings", response_model=SettingsResponse)
async def get_settings():
    cfg = _get_config()
    llm_available = False
    try:
        from app.generation.llm_interface import get_llm_provider
        provider = get_llm_provider(cfg)
        llm_available = provider.is_available()
    except Exception:
        pass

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


@app.put("/settings")
async def update_settings(settings: SettingsUpdate):
    cfg = _get_config()
    updated = {}
    for field, value in settings.model_dump(exclude_none=True).items():
        if hasattr(cfg, field):
            setattr(cfg, field, value)
            updated[field] = value

    # Validate weights
    if any(f in updated for f in ["alpha", "beta", "gamma"]):
        total = cfg.alpha + cfg.beta + cfg.gamma
        if abs(total - 1.0) > 0.01:
            raise HTTPException(
                status_code=400,
                detail=f"α + β + γ must equal 1.0 (got {total:.3f})",
            )

    # Reset pipeline if config changed
    _state.pop("pipeline", None)

    return {"message": "Settings updated", "updated": updated}


# ── Startup ──────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    # Ensure data directories exist
    for d in ["data/documents", "data/qasper", "data/processed",
              "data/vector_store", "experiments/results", "experiments/logs"]:
        Path(d).mkdir(parents=True, exist_ok=True)
