"""
Comprehensive Pydantic Settings configuration for the ACWM project.

Reads from .env files and environment variables. Provides a cached singleton
via get_settings() for use throughout the application.

Paper specs encoded:
- B(q) = B_min + f(q)  with budget_min / budget_max bounds
- S(p,q) = α·Sim_sem + β·Lex + γ·Info  where α+β+γ = 1
- M(p) = S(p,q) - λ·max Sim(p,p')  (MMR diversity)
- Chunk size 512, overlap 64, candidate pool 20
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# Resolve project root so relative paths in .env work correctly
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[2]  # …/ACWM


class ACWMSettings(BaseSettings):
    """Central configuration for every ACWM subsystem."""

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # ── LLM Configuration ─────────────────────────────────────────────────
    llm_provider: Literal["openai", "google", "local", "mock"] = Field(
        default="mock",
        description="Active LLM backend.  'mock' returns canned responses.",
    )

    # OpenAI
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_model: str = Field(default="gpt-4o-mini", description="OpenAI model name")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="OpenAI-compatible API base URL (no trailing slash required)",
    )

    # Google Gemini
    google_api_key: str = Field(default="", description="Google AI API key")
    google_model: str = Field(
        default="gemini-1.5-flash", description="Google Gemini model name"
    )
    google_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta",
        description="Google Generative Language API base URL",
    )

    # Local (e.g. Ollama)
    local_llm_url: str = Field(
        default="http://localhost:11434", description="Local LLM endpoint"
    )
    local_llm_model: str = Field(
        default="llama3", description="Local LLM model identifier"
    )

    # ── Embedding Configuration ───────────────────────────────────────────
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence-transformer embedding model",
    )
    embedding_dimension: int = Field(
        default=384, ge=1, description="Dimensionality of the embedding vectors"
    )

    # ── Vector Store ──────────────────────────────────────────────────────
    vector_store_type: Literal["faiss", "chroma", "pgvector"] = Field(
        default="faiss", description="Vector store backend"
    )
    vector_store_path: str = Field(
        default="data/vector_store", description="Path to persisted vector index"
    )

    # ── Database & Object Storage (Phase 2) ───────────────────────────────
    database_url: str = Field(default="", description="PostgreSQL connection URL")
    default_tenant_id: str = Field(
        default="00000000-0000-0000-0000-000000000001",
        description="Default tenant UUID for RLS",
    )
    storage_backend: Literal["local", "s3"] = Field(
        default="local", description="Raw document storage backend"
    )
    s3_endpoint_url: str = Field(default="", description="S3-compatible endpoint URL")
    s3_bucket: str = Field(default="acwm-documents", description="Object storage bucket")
    s3_region: str = Field(default="us-east-1", description="Object storage region")
    s3_access_key_id: str = Field(default="", description="Object storage access key")
    s3_secret_access_key: str = Field(default="", description="Object storage secret key")
    s3_force_path_style: bool = Field(
        default=True, description="Path-style URLs (required for Neon/SeaweedFS)"
    )

    # ── Chunking ──────────────────────────────────────────────────────────
    chunk_size: int = Field(
        default=512, ge=1, description="Tokens per chunk (paper spec: 512)"
    )
    chunk_overlap: int = Field(
        default=64, ge=0, description="Overlapping tokens between chunks (paper spec: 64)"
    )

    # ── ACWM Parameters ───────────────────────────────────────────────────
    candidate_pool_size: int = Field(
        default=20,
        ge=1,
        description="Number of candidate passages to retrieve (paper spec: 20)",
    )
    budget_min_tokens: int = Field(
        default=256,
        ge=1,
        alias="BUDGET_MIN_TOKENS",
        description="B_min - minimum adaptive context budget in tokens",
    )
    budget_max_tokens: int = Field(
        default=2048,
        ge=1,
        alias="BUDGET_MAX_TOKENS",
        description="B_max - maximum adaptive context budget in tokens",
    )
    alpha: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Weight for semantic similarity in S(p,q)",
    )
    beta: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Weight for lexical overlap in S(p,q)",
    )
    gamma: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Weight for information content in S(p,q)",
    )
    mmr_lambda: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="λ for MMR diversity trade-off",
    )

    # ── Paths ─────────────────────────────────────────────────────────────
    documents_path: str = Field(
        default="data/documents", description="Root dir for raw documents"
    )
    qasper_path: str = Field(
        default="data/qasper", description="QASPER dataset location"
    )
    processed_path: str = Field(
        default="data/processed", description="Pre-processed / cached artefacts"
    )
    experiments_path: str = Field(
        default="experiments", description="Experiment output directory"
    )

    # ── Server ────────────────────────────────────────────────────────────
    backend_host: str = Field(default="0.0.0.0", description="FastAPI bind address")
    backend_port: int = Field(default=8000, ge=1, le=65535, description="FastAPI port")
    frontend_port: int = Field(
        default=8501, ge=1, le=65535, description="Streamlit port"
    )
    request_timeout_seconds: float = Field(
        default=30.0, gt=0, description="Outbound HTTP request timeout in seconds"
    )
    max_upload_size_mb: int = Field(
        default=10, ge=1, le=512, description="Maximum upload size in megabytes"
    )
    cors_allow_origins: str = Field(
        default="http://localhost:8501,http://127.0.0.1:8501",
        description="Comma-separated list of allowed CORS origins",
    )

    # ── Derived helpers ───────────────────────────────────────────────────

    @model_validator(mode="after")
    def _check_weights_and_budgets(self) -> "ACWMSettings":
        """Run after all fields are set so we can cross-validate."""
        self.validate_weights()
        if self.budget_min_tokens > self.budget_max_tokens:
            raise ValueError(
                f"budget_min_tokens ({self.budget_min_tokens}) must be "
                f"<= budget_max_tokens ({self.budget_max_tokens})"
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be "
                f"< chunk_size ({self.chunk_size})"
            )
        return self

    def validate_weights(self) -> None:
        """Assert α + β + γ = 1 (within floating-point tolerance)."""
        total = self.alpha + self.beta + self.gamma
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Scoring weights must sum to 1.0: "
                f"α({self.alpha}) + β({self.beta}) + γ({self.gamma}) = {total}"
            )

    def resolve_path(self, relative: str) -> Path:
        """Return *relative* resolved against the project root."""
        p = Path(relative)
        if p.is_absolute():
            return p
        return _PROJECT_ROOT / p

    @property
    def resolved_documents_path(self) -> Path:
        return self.resolve_path(self.documents_path)

    @property
    def resolved_qasper_path(self) -> Path:
        return self.resolve_path(self.qasper_path)

    @property
    def resolved_processed_path(self) -> Path:
        return self.resolve_path(self.processed_path)

    @property
    def resolved_experiments_path(self) -> Path:
        return self.resolve_path(self.experiments_path)

    @property
    def resolved_vector_store_path(self) -> Path:
        return self.resolve_path(self.vector_store_path)

    @property
    def project_root(self) -> Path:
        return _PROJECT_ROOT


@lru_cache(maxsize=1)
def get_settings() -> ACWMSettings:
    """Return a process-wide singleton of :class:`ACWMSettings`.

    The first call constructs the object (reading .env / env-vars);
    subsequent calls return the cached instance.
    """
    return ACWMSettings()