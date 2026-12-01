"""
ACWM Phase-1 contract schemas.

Pydantic v2 data models defining the stable input/output contract of the ACWM
8-stage pipeline. Phase 1 is contract-only: no retrieval, hybrid scoring, MMR,
conditional compression, context assembly, or LLM generation is implemented
here. Defaults and field names match ``app.backend.main`` expectations exactly.

Python 3.9.6 compatible: ``Optional``/``Union`` from ``typing``; no PEP 604
union syntax; no built-in generic subscripting.
"""

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

__all__ = [
    "QueryType",
    "QueryAnalysis",
    "BudgetEstimate",
    "ScoredPassage",
    "SelectionResult",
    "CompressionResult",
    "AssembledContext",
    "Answer",
    "PipelineResult",
]


# ---------------------------------------------------------------------------
# Query analysis (Stage 1)
# ---------------------------------------------------------------------------


class QueryType(str, Enum):
    """The five ACWM query categories (locked contract)."""

    FACTUAL = "factual"
    COMPARATIVE = "comparative"
    MULTI_HOP = "multi-hop"
    SUMMARIZATION = "summarization"
    MULTI_SECTION = "multi-section"


class QueryAnalysis(BaseModel):
    """Output of Stage 1 (query analysis/classification)."""

    query_type: QueryType
    complexity_score: float = Field(..., ge=0.0, le=1.0)
    evidence_requirement: str
    estimated_passages: int = Field(..., ge=1)
    confidence: float = Field(..., ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Adaptive budget (Stage 2)
# ---------------------------------------------------------------------------


class BudgetEstimate(BaseModel):
    """Output of Stage 2. ``B(q) = B_min + f(q)`` bounded by min/max."""

    budget_tokens: int = Field(..., ge=1)
    budget_min: int = Field(..., ge=1)
    budget_max: int = Field(..., ge=1)
    adjustment: float
    reason: str


# ---------------------------------------------------------------------------
# Scoring / ranking (Stage 4) and diversity selection (Stage 5)
# ---------------------------------------------------------------------------


class ScoredPassage(BaseModel):
    """A retrieved passage with hybrid-scoring and selection metadata."""

    chunk_id: str
    text: str
    doc_id: str
    doc_filename: str
    page_num: Optional[int] = None
    position: int = 0
    token_count: int = 0
    semantic_sim: float = 0.0
    lexical_rel: float = 0.0
    informativeness: float = 0.0
    hybrid_score: float = 0.0
    mmr_score: Optional[float] = None
    redundancy_penalty: Optional[float] = None
    selection_rank: Optional[int] = None
    original_order: int = 0


class SelectionResult(BaseModel):
    """Output of Stages 5-6 (MMR diversity selection + budget check)."""

    selected_passages: List[ScoredPassage]
    mmr_scores: Dict[str, float]
    redundancy_penalties: Dict[str, float]
    total_tokens: int = 0
    budget_tokens: int = 0


# ---------------------------------------------------------------------------
# Conditional extractive compression (Stage 7)
# ---------------------------------------------------------------------------


class CompressionResult(BaseModel):
    """Output of Stage 7. Compression runs only when context exceeds budget."""

    was_compressed: bool
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    retained_sentences: List[str]
    removed_sentences: List[str] = Field(default_factory=list)
    removed_count: int = 0


# ---------------------------------------------------------------------------
# Context assembly (Stage 8) and generation
# ---------------------------------------------------------------------------


class AssembledContext(BaseModel):
    """Output of Stage 8 context assembly (document-order reorder + query)."""

    context_text: str
    total_tokens: int
    passages: List[ScoredPassage]
    original_order: List[str]
    query: str
    budget_tokens: int


class Answer(BaseModel):
    """Generation output from the pluggable LLM provider."""

    answer: str
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    is_mock: bool
    provider: str
    model: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


# ---------------------------------------------------------------------------
# Full pipeline result
# ---------------------------------------------------------------------------


class PipelineResult(BaseModel):
    """Complete result of one ACWM pipeline run."""

    query: str
    query_analysis: QueryAnalysis
    budget_estimate: BudgetEstimate
    scored_passages: List[ScoredPassage]
    selection_result: SelectionResult
    compression_result: CompressionResult
    assembled_context: AssembledContext
    answer: Optional[Answer] = None
    timing: Dict[str, float] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
