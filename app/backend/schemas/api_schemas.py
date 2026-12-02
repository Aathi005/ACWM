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


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    num_pages: int
    num_chunks: int
    upload_time: str


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]
    total_documents: int
    total_chunks: int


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
    method: str = Field("acwm", description="Method to use: acwm, fixed_topk, full_context, reranked, fixed_compression")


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
    sources: List[Dict[str, Any]] = []
    is_mock: bool = False
    timing: Dict[str, float] = {}
    metadata: Dict[str, Any] = {}


# ── Benchmark Schemas ────────────────────────────────────────────
class BenchmarkRequest(BaseModel):
    methods: List[str] = Field(
        default=["acwm", "fixed_topk", "full_context", "reranked", "fixed_compression"],
        description="Methods to benchmark",
    )
    num_samples: int = Field(10, ge=1, le=1000)
    dataset_split: str = Field("dev", description="Dataset split to use")


class MethodMetrics(BaseModel):
    method_name: str
    answer_relevance: Optional[float] = None
    faithfulness: Optional[float] = None
    evidence_coverage: Optional[float] = None
    recall_at_5: Optional[float] = None
    context_tokens: float = 0
    latency_ms: float = 0
    token_reduction_pct: Optional[float] = None
    unavailable_metrics: List[str] = []


class BenchmarkResponse(BaseModel):
    results: Dict[str, MethodMetrics]
    num_queries: int
    paper_reported: Dict[str, MethodMetrics]
    comparison: Dict[str, Any]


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


# ── Health ───────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    version: str
    llm_provider: str
    llm_available: bool
    documents_indexed: int
    total_chunks: int
    embedding_model: str
    vector_store: str
    embedding_fallback: bool
