"""
Shared ingestion schemas for ACWM (Phase 1).

Thin re-export module — defines NO new schemas, avoiding duplicates and
circular imports. Canonical models live in their existing modules:

  - `app.ingestion.chunker.Chunk`
  - `app.ingestion.text_extractor.PageContent`, `.ExtractedDocument`
  - `app.ingestion.document_loader.DocumentInfo`, `.DocumentStore`

`Chunk` fields (see `app.ingestion.chunker.Chunk`): `chunk_id`, `doc_id`,
`doc_filename`, `text`, `page_num`, `position`, `token_count`.
`app.backend.main` continues to use `app.ingestion.chunker.Chunk`.

Strict Python 3.9.6.
"""

from app.ingestion.chunker import Chunk
from app.ingestion.document_loader import DocumentInfo, DocumentStore
from app.ingestion.text_extractor import ExtractedDocument, PageContent

__all__ = [
    "Chunk",
    "DocumentInfo",
    "DocumentStore",
    "PageContent",
    "ExtractedDocument",
]
