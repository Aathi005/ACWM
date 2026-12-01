"""Phase-1 import contract tests (Python 3.9.6, no network, mock LLM).

Verifies all required public entry points are importable and that no
``X | Y`` / builtin-generic syntax is needed. Nothing here calls
``app.frontend.dashboard.main`` or requires faiss/sentence-transformers/
torch/tiktoken/rank-bm25/python-docx/QASPER.
"""
from __future__ import annotations

from fastapi import FastAPI


def test_python39_compatible_imports():
    """All Phase-1 modules and symbols import under Python 3.9.6."""
    import app.backend.main  # noqa: F401

    assert app.backend.main.app is not None
    assert isinstance(app.backend.main.app, FastAPI)

    import app.frontend.dashboard  # noqa: F401

    assert callable(app.frontend.dashboard.main)

    from app.acwm.pipeline import ACWMPipeline  # noqa: F401
    from app.acwm.schemas import PipelineResult, QueryType  # noqa: F401
    from app.vector_store.base import (  # noqa: F401
        ChunkMetadata,
        VectorMatch,
        VectorRecord,
        VectorStore,
    )
    from app.ingestion.schemas import (  # noqa: F401
        Chunk,
        DocumentInfo,
        DocumentStore,
        ExtractedDocument,
        PageContent,
    )
    from app.generation.llm_interface import (  # noqa: F401
        LLMProvider,
        get_llm_provider,
    )
    from app.generation.providers.mock import MockProvider  # noqa: F401
    from app.utils.config import ACWMSettings, get_settings  # noqa: F401
    from app.utils.logging_utils import (  # noqa: F401
        PIPELINE_STAGES,
        PipelineStage,
        PipelineTimer,
    )

    # Confirm imported symbols are real objects, not None placeholders.
    assert ACWMPipeline is not None
    assert PipelineResult is not None
    assert QueryType is not None
    assert VectorStore is not None
    assert VectorRecord is not None
    assert VectorMatch is not None
    assert ChunkMetadata is not None
    assert Chunk is not None
    assert DocumentInfo is not None
    assert DocumentStore is not None
    assert PageContent is not None
    assert ExtractedDocument is not None
    assert LLMProvider is not None
    assert get_llm_provider is not None
    assert MockProvider is not None
    assert ACWMSettings is not None
    assert get_settings is not None
    assert PipelineStage is not None
    assert PIPELINE_STAGES is not None
    assert PipelineTimer is not None


def test_backend_main_app_importable_with_mock():
    """``app.backend.main.app`` is a FastAPI app; mock provider selected."""
    import app.backend.main
    from app.utils.config import get_settings

    assert app.backend.main.app is not None
    assert isinstance(app.backend.main.app, FastAPI)
    assert get_settings().llm_provider == "mock"


def test_dashboard_stub_importable():
    """Importing ``app.frontend.dashboard`` does not call ``main``."""
    import app.frontend.dashboard

    assert app.frontend.dashboard.main is not None
    assert callable(app.frontend.dashboard.main)
