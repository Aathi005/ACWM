---
name: rag-pipeline
description: Document ingestion, chunking, embeddings, and retrieval workflow
---
# RAG Pipeline Rules
- Supported inputs: PDF (PyMuPDF), DOCX (python-docx), TXT/Markdown.
- Chunking defaults: `CHUNK_SIZE=512` tokens, `CHUNK_OVERLAP=64` tokens (track doc_id, chunk_id, original order/position).
- Embedding default: `all-MiniLM-L6-v2` (384 dims) via `sentence-transformers`.
- Candidate retrieval: over-provision `CANDIDATE_POOL_SIZE=20` passages before ACWM filtering.
- Reorder final retained passages back to original document order before prompt assembly.
