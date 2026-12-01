"""Phase-1 PipelineStage / PipelineTimer / logging contract tests.

Exactly 8 locked stage names; no old stage names. ``PipelineTimer.time`` +
``as_dict``. ``setup_logging`` accepts ``Union[int, str]`` (not ``int | str``).
Python 3.9.6 strict.
"""
from __future__ import annotations

import inspect
from typing import get_args

from app.utils.logging_utils import (
    PIPELINE_STAGES,
    PipelineStage,
    PipelineTimer,
    setup_logging,
)

EXPECTED_STAGES = [
    "query_analysis",
    "adaptive_context_budget",
    "over_provisioned_retrieval",
    "hybrid_relevance_ranking",
    "mmr_diversity_selection",
    "budget_check",
    "conditional_extractive_compression",
    "context_assembly_generation",
]

OLD_STAGE_NAMES = [
    "budget_estimation",
    "retrieval",
    "ranking",
    "diversity_selection",
    "compression",
    "context_assembly",
    "generation",
]


def test_exactly_eight_pipeline_stages():
    assert list(PIPELINE_STAGES) == EXPECTED_STAGES
    assert len(PIPELINE_STAGES) == 8
    assert len(list(get_args(PipelineStage))) == 8


def test_pipeline_stage_literal_matches_pipeline_stages():
    assert set(get_args(PipelineStage)) == set(EXPECTED_STAGES)
    assert set(get_args(PipelineStage)) == set(PIPELINE_STAGES)


def test_no_old_stage_names():
    stages = set(PIPELINE_STAGES) | set(get_args(PipelineStage))
    for old in OLD_STAGE_NAMES:
        assert old not in stages
    # Specifically, old names are absent.
    assert "budget_estimation" not in stages
    assert "retrieval" not in stages
    assert "ranking" not in stages
    assert "diversity_selection" not in stages
    assert "compression" not in stages
    assert "context_assembly" not in stages
    assert "generation" not in stages


def test_pipeline_timer_time_context_and_as_dict():
    pt = PipelineTimer()
    with pt.time("query_analysis"):
        pass
    with pt.time("adaptive_context_budget"):
        pass
    data = pt.as_dict()
    assert isinstance(data, dict)
    assert "query_analysis" in data
    assert "adaptive_context_budget" in data
    assert isinstance(data["query_analysis"], float)
    assert set(data.keys()).issubset(set(PIPELINE_STAGES))
    # as_dict returns elapsed ms.
    assert data["query_analysis"] >= 0.0


def test_setup_logging_accepts_int_and_str_level():
    # Union[int, str], not int | str.
    setup_logging(level=1)
    setup_logging(level="INFO")
    sig = inspect.signature(setup_logging)
    ann = str(sig.parameters["level"].annotation)
    assert "|" not in ann
    src = inspect.getsource(setup_logging)
    assert "int | str" not in src
    assert "Union[int, str]" in src
