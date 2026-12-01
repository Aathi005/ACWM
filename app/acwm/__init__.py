"""
ACWM (Adaptive Context-Window Manager) package.

Phase 1: contract-only schemas + interface-only ``ACWMPipeline`` stub.
No retrieval, MMR, compression, assembly, or LLM logic is implemented here.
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

__all__ = [
    "ACWMPipeline",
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
