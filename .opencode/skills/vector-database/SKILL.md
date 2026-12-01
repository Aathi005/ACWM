---
name: vector-database
description: FAISS and Chroma vector store adapters and persistence rules
---
# Vector Database Rules
- Default store: `VECTOR_STORE_TYPE=faiss` persisted under `data/vector_store` (gitignored).
- Provide a clean adapter interface so FAISS (default) and ChromaDB remain swappable.
- Store passage text, metadata (doc_id, chunk_index, section/page, token_count), and embeddings so pairwise similarity for MMR does not recompute embeddings unnecessarily.
- Handle empty-index queries gracefully without crashing.
