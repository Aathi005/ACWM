"""Pydantic schemas for the ACWM backend API."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import AliasChoices, BaseModel, ConfigDict, Field


# ── Document Schemas ─────────────────────────────────────────────
class DocumentUploadResponse(BaseModel):
    doc_id: str
    filename: str
    num_pages: int
    num_chunks: int
    message: str
    # ── Measured ingestion / index telemetry (per uploaded file) ────
    total_tokens: int = 0
    avg_chunk_tokens: float = 0.0
    size_bytes: int = 0
    file_type: str = ""
    stage_timings: Dict[str, float] = Field(default_factory=dict)
    index_rebuilt: bool = False


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    num_pages: int
    num_chunks: int
    upload_time: str
    # ── Derived per-document retrieval fields (measured, additive) ──
    total_tokens: int = 0
    avg_chunk_tokens: float = 0.0
    size_bytes: Optional[int] = None
    file_type: str = ""


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]
    total_documents: int
    total_chunks: int
    # ── Index telemetry (same helpers as /health and /stats) ────────
    total_indexed_tokens: int = 0
    index_vectors: int = 0
    embedding_dim: str = ""
    index_size_mb: float = 0.0


class DocumentRemoveResponse(BaseModel):
    doc_id: str
    message: str


class ChunkInfo(BaseModel):
    chunk_id: str
    doc_id: str
    doc_filename: str
    text: str
    page_num: Optional[int] = None
    position: int
    token_count: int


class DocumentChunksResponse(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int
    chunks: List[ChunkInfo]


class IndexRebuildResponse(BaseModel):
    message: str
    documents_indexed: int
    total_chunks: int


# ── Query Schemas ────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User query")
    skip_generation: bool = Field(False, description="Skip LLM generation for debugging")
    method: Optional[str] = Field(
        "acwm",
        description=(
            "Method to use: acwm, fixed_topk, full_context, reranked, "
            "fixed_compression (blank/None defaults to acwm)"
        ),
    )
    budget_override: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Experimental (ACWM only): override the adaptive context budget "
            "in tokens for this request; the measured estimate is preserved "
            "in metadata."
        ),
    )
    candidate_pool_size: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description=(
            "Experimental (ACWM only): override the candidate pool size for "
            "this request without changing the configured pool."
        ),
    )


class PassageInfo(BaseModel):
    chunk_id: str
    text: str
    doc_filename: str
    page_num: Optional[int] = None
    hybrid_score: Optional[float] = None
    semantic_score: Optional[float] = None
    lexical_score: Optional[float] = None
    informativeness: Optional[float] = None
    mmr_score: Optional[float] = None
    redundancy_penalty: Optional[float] = None
    selection_rank: Optional[int] = None
    # ── Retrieval metadata for inspection (additive) ────────────────
    doc_id: str = ""
    position: int = 0
    token_count: int = 0


class QueryAnalysisResponse(BaseModel):
    query_type: str
    complexity_score: float
    evidence_requirement: str
    estimated_passages: int
    confidence: float


class BudgetEstimateResponse(BaseModel):
    budget_tokens: int
    budget_min: int
    budget_max: int
    adjustment: float
    reason: str


class CompressionInfo(BaseModel):
    was_compressed: bool
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    retained_sentences: int
    removed_count: int


class QueryResponse(BaseModel):
    query: str
    query_analysis: QueryAnalysisResponse
    budget_estimate: BudgetEstimateResponse
    candidates: List[PassageInfo]
    selected_passages: List[PassageInfo]
    compression: CompressionInfo
    context_text: str
    context_tokens: int
    answer: Optional[str] = None
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    is_mock: bool = False
    timing: Dict[str, float] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    # Method that produced this response (Phase 6).
    method: str = "acwm"
    # Stage-8 assembled context in true document order: the chunk ids and the
    # passages must always agree (``assembled_passage_ids[i] ==
    # assembled_passages[i].chunk_id``).
    assembled_passage_ids: List[str] = Field(default_factory=list)
    assembled_passages: List[PassageInfo] = Field(default_factory=list)


# ── Benchmark Schemas ────────────────────────────────────────────
class BenchmarkRequest(BaseModel):
    methods: List[str] = Field(
        default_factory=lambda: [
            "acwm",
            "fixed_topk",
            "full_context",
            "reranked",
            "fixed_compression",
        ],
        description="Methods to benchmark",
    )
    num_samples: int = Field(10, ge=1, le=1000)
    dataset_split: str = Field("dev", description="Dataset split to use")
    use_builtin_fixture: bool = Field(
        False,
        description=(
            "Benchmark the deterministic built-in fixture instead of the indexed "
            "documents + local QASPER-format fixture"
        ),
    )
    seed: int = Field(42, ge=0, description="Recorded provenance seed")


class MethodMetrics(BaseModel):
    method_name: str
    answer_relevance: Optional[float] = None
    faithfulness: Optional[float] = None
    evidence_coverage: Optional[float] = None
    recall_at_5: Optional[float] = None
    context_tokens: float = 0
    latency_ms: float = 0
    token_reduction_pct: Optional[float] = None
    unavailable_metrics: List[str] = Field(default_factory=list)


class BenchmarkResponse(BaseModel):
    results: Dict[str, MethodMetrics]
    num_queries: int
    paper_reported: Dict[str, MethodMetrics] = Field(default_factory=dict)
    comparison: Dict[str, Any]
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding_fallback: bool = False
    is_mock: bool = False


# ── Settings Schemas ─────────────────────────────────────────────
class SettingsUpdate(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    embedding_model: Optional[str] = None
    llm_provider: Optional[str] = None
    candidate_pool_size: Optional[int] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    budget_min_tokens: Optional[int] = Field(
        default=None,
        validation_alias=AliasChoices(
            "budget_min_tokens",
            "budget_min",
            "BUDGET_MIN_TOKENS",
            "BUDGET_MIN",
        ),
    )
    budget_max_tokens: Optional[int] = Field(
        default=None,
        validation_alias=AliasChoices(
            "budget_max_tokens",
            "budget_max",
            "BUDGET_MAX_TOKENS",
            "BUDGET_MAX",
        ),
    )
    alpha: Optional[float] = None
    beta: Optional[float] = None
    gamma: Optional[float] = None
    mmr_lambda: Optional[float] = None


class SettingsResponse(BaseModel):
    embedding_model: str
    llm_provider: str
    candidate_pool_size: int
    chunk_size: int
    chunk_overlap: int
    budget_min: int
    budget_max: int
    alpha: float
    beta: float
    gamma: float
    mmr_lambda: float
    llm_available: bool
    vector_store_type: str


# ── Health / Stats ───────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    version: str
    llm_provider: str
    llm_model: str = ""
    llm_available: bool
    documents_indexed: int
    total_chunks: int
    embedding_model: str
    vector_store: str
    vector_store_index: str = ""
    vector_store_metric: str = ""
    embedding_fallback: bool
    # ── Corpus / index telemetry (shared with ``/stats``) ──────────
    embedding_dim: str = ""
    total_indexed_tokens: int = 0
    avg_chunk_tokens: float = 0.0
    index_size_mb: float = 0.0
    # ── ACWM pipeline telemetry (session-scoped, cold start neutral) ─
    pipeline_runs: int = 0
    avg_retrieval_latency_ms: Optional[float] = None
    compression_trigger_rate: Optional[float] = None
    mean_budget_utilization: Optional[float] = None


class StatsResponse(BaseModel):
    """Corpus/index statistics plus session ACWM pipeline telemetry."""

    documents_indexed: int
    total_chunks: int
    embedding_dim: str
    total_indexed_tokens: int
    avg_chunk_tokens: float
    index_size_mb: float
    pipeline_runs: int = 0
    avg_retrieval_latency_ms: Optional[float] = None
    compression_trigger_rate: Optional[float] = None
    mean_budget_utilization: Optional[float] = None
