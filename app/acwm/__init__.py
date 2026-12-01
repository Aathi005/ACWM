"""
ACWM (Adaptive Context-Window Manager) package.

Phase 1 shipped the locked contract schemas; Phase 3 adds the executable
8-stage pipeline:

1. ``query_analysis``        — :class:`app.acwm.query_analysis.QueryAnalyzer`
2. ``adaptive_context_budget`` — :class:`app.acwm.budget.BudgetEstimator`
3. ``over_provisioned_retrieval`` — ``app.retrieval.candidate_retriever``
4. ``hybrid_relevance_ranking`` — :class:`app.acwm.scoring.HybridScorer`
5. ``mmr_diversity_selection`` — :class:`app.acwm.mmr.MMRSelector`
6. ``budget_check``           — inside :class:`app.acwm.pipeline.ACWMPipeline`
7. ``conditional_extractive_compression`` —
   :class:`app.acwm.compression.ExtractiveCompressor`
8. ``context_assembly_generation`` — :class:`app.acwm.assembly.ContextAssembler`
   plus the pluggable LLM provider
"""

from app.acwm.schemas import (
    Answer,
    AssembledContext,
    BudgetEstimate,
    CompressionResult,
    PipelineResult,
    QueryAnalysis,
    QueryType,
    ScoredPassage,
    SelectionResult,
)
from app.acwm.pipeline import ACWMPipeline

# Stage implementations and their module-level constants.
from app.acwm.query_analysis import PRIORITY, QueryAnalyzer
from app.acwm.budget import (
    BAND_POSITIONS,
    DEFAULT_BUDGET_MAX,
    DEFAULT_BUDGET_MIN,
    BudgetEstimator,
)
from app.acwm.scoring import (
    DEFAULT_ALPHA,
    DEFAULT_BETA,
    DEFAULT_GAMMA,
    STOPWORDS,
    HybridScorer,
)
from app.acwm.mmr import DEFAULT_MMR_LAMBDA, MMRSelector
from app.acwm.compression import ExtractiveCompressor
from app.acwm.assembly import PROMPT_TEMPLATE, ContextAssembler

__all__ = [
    # Core pipeline
    "ACWMPipeline",
    # Schemas (locked Phase-1 contract)
    "QueryType",
    "QueryAnalysis",
    "BudgetEstimate",
    "ScoredPassage",
    "SelectionResult",
    "CompressionResult",
    "AssembledContext",
    "Answer",
    "PipelineResult",
    # Stage components
    "QueryAnalyzer",
    "BudgetEstimator",
    "HybridScorer",
    "MMRSelector",
    "ExtractiveCompressor",
    "ContextAssembler",
    # Stage constants / helpers
    "PRIORITY",
    "BAND_POSITIONS",
    "DEFAULT_BUDGET_MIN",
    "DEFAULT_BUDGET_MAX",
    "DEFAULT_ALPHA",
    "DEFAULT_BETA",
    "DEFAULT_GAMMA",
    "STOPWORDS",
    "DEFAULT_MMR_LAMBDA",
    "PROMPT_TEMPLATE",
]
