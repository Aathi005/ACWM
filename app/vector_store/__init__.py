"""
`app.vector_store` — replaceable vector-store contracts + Phase-2 FAISS backend.

Phase-1 contracts (`VectorStore`, `ChunkMetadata`, `VectorRecord`,
`VectorMatch`) plus the concrete `FAISSVectorStore` (default
`VECTOR_STORE_TYPE=faiss`) and `create_vector_store` factory.

`VectorStore` is a `@runtime_checkable` `typing.Protocol`; backends satisfy it
structurally. `base.py` is unmodified. No ranking/MMR/compression here.
"""

from app.vector_store.base import (
    ChunkMetadata,
    VectorMatch,
    VectorRecord,
    VectorStore,
)
from app.vector_store.faiss_store import FAISSVectorStore
from app.vector_store.factory import create_vector_store

__all__ = [
    "ChunkMetadata",
    "VectorMatch",
    "VectorRecord",
    "VectorStore",
    "FAISSVectorStore",
    "create_vector_store",
]
