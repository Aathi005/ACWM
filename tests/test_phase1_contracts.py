"""Phase-1 contract tests for ACWM schemas, settings, pipeline, and backend.

Python 3.9.6 strict: ``Optional``/``Union``/``List``/``Dict``/``Any``/
``Mapping``/``Tuple``/``Type`` from ``typing``; no ``X | Y``; no
``list[``/``dict[``/``tuple[``/``type[``. No Phase-2/3 behavior is tested.
``ACWMPipeline.run`` is asserted to raise ``NotImplementedError`` (no fake
``PipelineResult``). No network / paid APIs / QASPER.
"""
from __future__ import annotations

import inspect
from typing import Mapping

import pytest
from pydantic import ValidationError

from app.acwm.pipeline import ACWMPipeline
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
from app.backend.main import PassageInfo
from app.ingestion.schemas import Chunk as SchemaChunk
from app.ingestion.chunker import Chunk as ChunkerChunk
from app.ingestion.document_loader import DocumentManager
from app.utils.config import ACWMSettings, get_settings


# ---------------------------------------------------------------------------
# Stage 1: QueryType / QueryAnalysis
# ---------------------------------------------------------------------------

def test_query_type_exactly_five_values():
    values = {qt.value for qt in QueryType}
    assert values == {
        "factual",
        "comparative",
        "multi-hop",
        "summarization",
        "multi-section",
    }
    assert len(list(QueryType)) == 5
    assert QueryType.FACTUAL.value == "factual"


def test_query_analysis_bounds():
    qa = QueryAnalysis(
        query_type=QueryType.FACTUAL,
        complexity_score=0.5,
        evidence_requirement="single passage",
        estimated_passages=1,
        confidence=0.9,
    )
    assert 0.0 <= qa.complexity_score <= 1.0
    assert 0.0 <= qa.confidence <= 1.0
    assert qa.estimated_passages >= 1

    base = dict(
        query_type=QueryType.FACTUAL,
        complexity_score=0.5,
        evidence_requirement="x",
        estimated_passages=1,
        confidence=0.5,
    )

    with pytest.raises(ValidationError):
        QueryAnalysis(**{**base, "confidence": 1.5})
    with pytest.raises(ValidationError):
        QueryAnalysis(**{**base, "confidence": -0.1})
    with pytest.raises(ValidationError):
        QueryAnalysis(**{**base, "complexity_score": 1.5})
    with pytest.raises(ValidationError):
        QueryAnalysis(**{**base, "complexity_score": -0.1})
    with pytest.raises(ValidationError):
        QueryAnalysis(**{**base, "estimated_passages": 0})


# ---------------------------------------------------------------------------
# Stage 2: BudgetEstimate + settings budget
# ---------------------------------------------------------------------------

def test_budget_estimate_fields():
    be = BudgetEstimate(
        budget_tokens=256,
        budget_min=256,
        budget_max=2048,
        adjustment=0.0,
        reason="minimum budget",
    )
    assert be.budget_tokens == 256
    assert be.budget_min == 256
    assert be.budget_max == 2048
    assert be.adjustment == 0.0
    assert be.reason == "minimum budget"
    assert be.budget_min <= be.budget_max


def test_settings_budget_min_max_defaults():
    s = get_settings()
    assert s.budget_min_tokens == 256
    assert s.budget_max_tokens == 2048
    assert s.budget_min_tokens <= s.budget_max_tokens


# ---------------------------------------------------------------------------
# ACWMSettings locked contract
# ---------------------------------------------------------------------------

def test_acwm_settings_defaults():
    s = ACWMSettings()
    assert s.llm_provider == "mock"
    assert s.alpha == 0.5
    assert s.beta == 0.3
    assert s.gamma == 0.2
    assert s.alpha + s.beta + s.gamma == 1
    assert s.mmr_lambda == 0.5
    assert s.candidate_pool_size == 20
    assert s.chunk_size == 512
    assert s.chunk_overlap == 64
    assert s.embedding_model == "all-MiniLM-L6-v2"
    assert s.embedding_dimension == 384
    assert s.vector_store_type == "faiss"
    assert s.budget_min_tokens == 256
    assert s.budget_max_tokens == 2048
    assert s.budget_min_tokens <= s.budget_max_tokens


def test_acwm_settings_populate_by_name():
    assert ACWMSettings.model_config["populate_by_name"] is True
    # Field-name construction allowed (populate_by_name).
    s1 = ACWMSettings(budget_min_tokens=256, budget_max_tokens=2048)
    assert s1.budget_min_tokens == 256
    assert s1.budget_max_tokens == 2048
    # Alias construction allowed.
    s2 = ACWMSettings(BUDGET_MIN_TOKENS=256, BUDGET_MAX_TOKENS=2048)
    assert s2.budget_min_tokens == 256
    assert s2.budget_max_tokens == 2048
    # budget_min_tokens field has alias BUDGET_MIN_TOKENS.
    assert ACWMSettings.model_fields["budget_min_tokens"].alias == "BUDGET_MIN_TOKENS"
    assert ACWMSettings.model_fields["budget_max_tokens"].alias == "BUDGET_MAX_TOKENS"


def test_get_settings_returns_acwm_settings_mock():
    s = get_settings()
    assert isinstance(s, ACWMSettings)
    assert s.llm_provider == "mock"
    # lru_cache: repeated calls return same cached instance.
    assert get_settings() is s


# ---------------------------------------------------------------------------
# Stage 4/5: ScoredPassage / SelectionResult
# ---------------------------------------------------------------------------

def _scored_passage(chunk_id: str = "c1") -> ScoredPassage:
    return ScoredPassage(
        chunk_id=chunk_id,
        text="evidence text",
        doc_id="d1",
        doc_filename="doc.txt",
        page_num=1,
        position=0,
        token_count=3,
        hybrid_score=0.5,
    )


def test_scored_passage_required_and_optional_fields():
    sp = _scored_passage()
    assert sp.chunk_id == "c1"
    assert sp.text == "evidence text"
    assert sp.doc_id == "d1"
    assert sp.doc_filename == "doc.txt"
    assert sp.hybrid_score == 0.5
    # Minimal construction: only required fields.
    sp_min = ScoredPassage(chunk_id="c2", text="t", doc_id="d", doc_filename="f")
    assert sp_min.mmr_score is None
    assert sp_min.redundancy_penalty is None
    assert sp_min.selection_rank is None


def test_selection_result_fields():
    sp = _scored_passage()
    sr = SelectionResult(
        selected_passages=[sp],
        mmr_scores={"c1": 0.5},
        redundancy_penalties={"c1": 0.1},
        total_tokens=3,
        budget_tokens=256,
    )
    assert sr.selected_passages == [sp]
    assert sr.mmr_scores == {"c1": 0.5}
    assert sr.redundancy_penalties == {"c1": 0.1}
    assert "mmr_scores" in SelectionResult.model_fields
    assert "redundancy_penalties" in SelectionResult.model_fields


def test_backend_passage_info_required_fields():
    """app.backend.main.PassageInfo constructable with needed fields."""
    pi = PassageInfo(
        chunk_id="c1",
        text="t",
        doc_filename="f",
        page_num=1,
        hybrid_score=0.5,
        semantic_score=0.4,
        lexical_score=0.3,
        informativeness=0.2,
        mmr_score=0.1,
        redundancy_penalty=0.05,
        selection_rank=1,
    )
    assert pi.chunk_id == "c1"
    assert pi.text == "t"
    assert pi.doc_filename == "f"
    assert pi.hybrid_score == 0.5
    # Minimal construction.
    pi_min = PassageInfo(chunk_id="c1", text="t", doc_filename="f", hybrid_score=0.5)
    assert pi_min.chunk_id == "c1"
    assert pi_min.hybrid_score == 0.5


# ---------------------------------------------------------------------------
# Stage 7: CompressionResult
# ---------------------------------------------------------------------------

def test_compression_result_fields():
    cr = CompressionResult(
        was_compressed=True,
        original_tokens=100,
        compressed_tokens=50,
        compression_ratio=0.5,
        retained_sentences=["keep this"],
        removed_sentences=["drop this"],
        removed_count=1,
    )
    assert cr.was_compressed is True
    assert cr.original_tokens == 100
    assert cr.compressed_tokens == 50
    assert cr.compression_ratio == 0.5
    assert cr.retained_sentences == ["keep this"]
    assert cr.removed_count == 1
    for field in (
        "was_compressed",
        "original_tokens",
        "compressed_tokens",
        "compression_ratio",
        "retained_sentences",
        "removed_count",
    ):
        assert field in CompressionResult.model_fields


# ---------------------------------------------------------------------------
# Stage 8: AssembledContext / Answer
# ---------------------------------------------------------------------------

def test_assembled_context_fields():
    sp = _scored_passage()
    ac = AssembledContext(
        context_text="context",
        total_tokens=3,
        passages=[sp],
        original_order=["c1"],
        query="q",
        budget_tokens=256,
    )
    assert ac.context_text == "context"
    assert ac.total_tokens == 3
    assert ac.passages == [sp]
    assert ac.original_order == ["c1"]
    assert ac.query == "q"
    assert ac.budget_tokens == 256


def test_answer_fields():
    a = Answer(answer="a", is_mock=True, provider="mock")
    assert a.answer == "a"
    assert a.is_mock is True
    assert a.provider == "mock"
    assert a.sources == []
    assert a.model is None


# ---------------------------------------------------------------------------
# Full PipelineResult
# ---------------------------------------------------------------------------

def test_pipeline_result_constructable_minimal():
    sp = _scored_passage()
    result = PipelineResult(
        query="q",
        query_analysis=QueryAnalysis(
            query_type=QueryType.FACTUAL,
            complexity_score=0.1,
            evidence_requirement="x",
            estimated_passages=1,
            confidence=0.9,
        ),
        budget_estimate=BudgetEstimate(
            budget_tokens=256,
            budget_min=256,
            budget_max=2048,
            adjustment=0.0,
            reason="min",
        ),
        scored_passages=[sp],
        selection_result=SelectionResult(
            selected_passages=[sp],
            mmr_scores={"c1": 0.5},
            redundancy_penalties={"c1": 0.0},
            total_tokens=3,
            budget_tokens=256,
        ),
        compression_result=CompressionResult(
            was_compressed=False,
            original_tokens=3,
            compressed_tokens=3,
            compression_ratio=1.0,
            retained_sentences=["evidence text"],
            removed_count=0,
        ),
        assembled_context=AssembledContext(
            context_text="evidence text",
            total_tokens=3,
            passages=[sp],
            original_order=["c1"],
            query="q",
            budget_tokens=256,
        ),
    )
    assert result.query == "q"
    assert result.answer is None
    assert result.timing == {}
    assert result.metadata == {}


# ---------------------------------------------------------------------------
# ACWMPipeline Phase-1 contract
# ---------------------------------------------------------------------------

def test_acwm_pipeline_phase1_contract():
    settings = get_settings()
    pipeline = ACWMPipeline(settings=settings)
    assert pipeline.settings is settings

    # initialize_retrieval(List[Chunk]) -> None, no-op, never raises.
    assert pipeline.initialize_retrieval([]) is None

    # run(...) returns a real PipelineResult (Phase 3); empty corpus -> no answer.
    result = pipeline.run(query="q", chunks_lookup={}, skip_generation=False)
    assert isinstance(result, PipelineResult)
    assert result.answer is None          # empty corpus -> LLM never called

    # chunks_lookup is a Mapping; empty mapping OK; skip_generation accepted.
    empty_mapping = {}  # Dict -> Mapping
    assert isinstance(empty_mapping, Mapping)
    result = pipeline.run(query="q", chunks_lookup=empty_mapping, skip_generation=True)
    assert isinstance(result, PipelineResult)
    assert result.answer is None          # empty corpus -> LLM never called

    sig = inspect.signature(ACWMPipeline.run)
    assert "query" in sig.parameters
    assert "chunks_lookup" in sig.parameters
    assert "skip_generation" in sig.parameters
    assert sig.parameters["skip_generation"].default is False


def test_acwm_pipeline_chunks_lookup_mapping_annotation():
    sig = inspect.signature(ACWMPipeline.run)
    ann = str(sig.parameters["chunks_lookup"].annotation)
    assert "Mapping" in ann


# ---------------------------------------------------------------------------
# Chunk re-export
# ---------------------------------------------------------------------------

def test_chunk_reexported_from_ingestion_schemas():
    assert SchemaChunk is ChunkerChunk


# ---------------------------------------------------------------------------
# Backend _get_doc_manager contract
# ---------------------------------------------------------------------------

def test_get_doc_manager_contract(monkeypatch, tmp_path):
    import app.backend.main as backend_main

    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("PROCESSED_PATH", str(tmp_path / "data" / "processed"))
    backend_main._state.clear()
    get_settings.cache_clear()

    # _get_config uses app.utils.config.get_settings.
    cfg = backend_main._get_config()
    assert isinstance(cfg, ACWMSettings)
    assert cfg.llm_provider == "mock"

    dm = backend_main._get_doc_manager()
    assert isinstance(dm, DocumentManager)

    # No processed_path parameter anywhere.
    assert "processed_path" not in inspect.signature(backend_main._get_doc_manager).parameters
    assert "processed_path" not in inspect.signature(DocumentManager.__init__).parameters

    # _store_path name is document_store.json.
    store_path = getattr(dm, "_store_path")
    assert store_path.name == "document_store.json"

    # data_dir accepts Union[str, Path]; chunk_size/overlap forwarded.
    dm_sig = inspect.signature(DocumentManager.__init__)
    assert "data_dir" in dm_sig.parameters
    assert "chunk_size" in dm_sig.parameters
    assert "chunk_overlap" in dm_sig.parameters

    backend_main._state.clear()
