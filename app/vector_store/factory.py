"""
Vector-store factory (Phase 2).

``create_vector_store`` reads defaults from ``app.utils.config.get_settings()``
and returns a ``app.vector_store.base.VectorStore``. Only ``faiss`` is
supported; anything else (e.g. ``chroma``) raises a clear ``ValueError``.

Strict Python 3.9.6: ``Optional``/``Union``/``List``/``Dict`` from ``typing``;
no ``X | Y``; no lowercase builtin generics; no ``from __future__``.
"""

from pathlib import Path
from typing import Optional, Union

from app.vector_store.base import VectorStore
from app.vector_store.faiss_store import FAISSVectorStore

__all__ = ["create_vector_store", "SUPPORTED_VECTOR_STORE_TYPES"]

SUPPORTED_VECTOR_STORE_TYPES = ["faiss","pgvector"]

StorePath = Optional[Union[str, Path]]


def create_vector_store(
    vector_store_type: Optional[str] = None,
    dimension: Optional[int] = None,
    store_path: StorePath = None,
) -> VectorStore:
    """Construct a ``VectorStore``.

    ``vector_store_type or settings.vector_store_type`` (default ``faiss``).
    ``dimension or settings.embedding_dimension`` (default 384).
    ``faiss`` -> ``FAISSVectorStore(dimension=..., store_path=store_path or
    settings.resolved_vector_store_path)``. Unsupported types raise
    ``ValueError`` listing supported types (``faiss``).
    """
    from app.utils.config import get_settings

    settings = get_settings()

    # `None` means "use settings"; an explicitly passed empty string is an
    # unsupported type and must raise a clear ValueError (not silently fall back).
    vtype = settings.vector_store_type if vector_store_type is None else vector_store_type
    dim = settings.embedding_dimension if dimension is None else dimension

    if vtype == "faiss":
        path = settings.resolved_vector_store_path if store_path is None else store_path
        return FAISSVectorStore(dimension=dim, store_path=path)
    if vtype == "pgvector":
        if not settings.database_url:
            raise ValueError("DATABASE_URL must be set when VECTOR_STORE_TYPE=pgvector")
        from app.vector_store.pgvector_store import PgVectorStore

        return PgVectorStore(
            dsn=settings.database_url,
            tenant_id=settings.default_tenant_id,
            dimension=dim,
        )
	
    raise ValueError(
        f"Unsupported vector store type '{vtype}'. "
        f"Supported types: {', '.join(SUPPORTED_VECTOR_STORE_TYPES)}"
    )
