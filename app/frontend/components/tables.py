"""Row builders and Streamlit table wrappers for ACWM data.

The pure ``*_rows`` helpers return plain dictionaries keyed by the backend
field names (``doc_id``, ``filename``, ...) and never raise on empty or
malformed payloads.  Rendering helpers rename columns for display only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

import streamlit as st

_DOCUMENT_LABELS: Dict[str, str] = {
    "doc_id": "Document ID",
    "filename": "Filename",
    "num_pages": "Pages",
    "num_chunks": "Chunks",
    "upload_time": "Uploaded",
}

_CHUNK_LABELS: Dict[str, str] = {
    "chunk_id": "Chunk ID",
    "doc_id": "Document ID",
    "doc_filename": "Filename",
    "page_num": "Page",
    "position": "Position",
    "token_count": "Tokens",
    "text": "Text",
}

_PASSAGE_LABELS: Dict[str, str] = {
    "chunk_id": "Chunk ID",
    "doc_filename": "Filename",
    "page_num": "Page",
    "selection_rank": "Rank",
    "hybrid_score": "Hybrid score",
    "semantic_score": "Semantic",
    "lexical_score": "Lexical",
    "informativeness": "Informativeness",
    "mmr_score": "MMR score",
    "redundancy_penalty": "Redundancy penalty",
    "text": "Text",
}

_TEXT_PREVIEW_LIMIT = 180


def _as_int(value: Any) -> Any:
    """Best-effort int conversion that keeps unparsable values visible."""
    if value is None or isinstance(value, bool):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def _as_text(value: Any) -> str:
    """Return a string field, mapping ``None`` to an empty string."""
    if value is None:
        return ""
    return str(value)


def document_rows(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Build table rows from a ``GET /documents`` response payload."""
    if not isinstance(payload, Mapping):
        return []
    documents = payload.get("documents")
    if not isinstance(documents, (list, tuple)):
        return []

    rows: List[Dict[str, Any]] = []
    for document in documents:
        if not isinstance(document, Mapping):
            continue
        rows.append(
            {
                "doc_id": _as_text(document.get("doc_id")),
                "filename": _as_text(document.get("filename")),
                "num_pages": _as_int(document.get("num_pages")),
                "num_chunks": _as_int(document.get("num_chunks")),
                "upload_time": _as_text(document.get("upload_time")),
            }
        )
    return rows


def chunk_rows(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Build table rows from a ``GET /documents/{id}/chunks`` response payload."""
    if not isinstance(payload, Mapping):
        return []
    chunks = payload.get("chunks")
    if not isinstance(chunks, (list, tuple)):
        return []

    rows: List[Dict[str, Any]] = []
    for chunk in chunks:
        if not isinstance(chunk, Mapping):
            continue
        rows.append(
            {
                "chunk_id": _as_text(chunk.get("chunk_id")),
                "doc_id": _as_text(chunk.get("doc_id")),
                "doc_filename": _as_text(chunk.get("doc_filename")),
                "page_num": chunk.get("page_num"),
                "position": _as_int(chunk.get("position")),
                "token_count": _as_int(chunk.get("token_count")),
                "text": _as_text(chunk.get("text")),
            }
        )
    return rows


def passage_rows(passages: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Build table rows from a query response's passage list."""
    if not isinstance(passages, (list, tuple)):
        return []

    rows: List[Dict[str, Any]] = []
    for passage in passages:
        if not isinstance(passage, Mapping):
            continue
        rows.append(
            {
                "chunk_id": _as_text(passage.get("chunk_id")),
                "doc_filename": _as_text(passage.get("doc_filename")),
                "page_num": passage.get("page_num"),
                "selection_rank": passage.get("selection_rank"),
                "hybrid_score": passage.get("hybrid_score"),
                "semantic_score": passage.get("semantic_score"),
                "lexical_score": passage.get("lexical_score"),
                "informativeness": passage.get("informativeness"),
                "mmr_score": passage.get("mmr_score"),
                "redundancy_penalty": passage.get("redundancy_penalty"),
                "text": _as_text(passage.get("text")),
            }
        )
    return rows


def _display_rows(rows: List[Dict[str, Any]], labels: Mapping[str, str]) -> List[Dict[str, Any]]:
    """Rename keys for display and truncate long text previews."""
    display: List[Dict[str, Any]] = []
    for row in rows:
        item: Dict[str, Any] = {}
        for key, value in row.items():
            label = labels.get(key, key)
            if key == "text" and isinstance(value, str):
                if len(value) > _TEXT_PREVIEW_LIMIT:
                    value = value[: _TEXT_PREVIEW_LIMIT - 1] + "…"
            item[label] = value
        display.append(item)
    return display


def render_documents_table(payload: Mapping[str, Any]) -> None:
    """Render the document list from a ``GET /documents`` payload."""
    rows = document_rows(payload)
    if not rows:
        st.info("No documents are indexed yet. Upload a document to get started.")
        return
    st.dataframe(_display_rows(rows, _DOCUMENT_LABELS), hide_index=True)


def render_chunks_table(payload: Mapping[str, Any]) -> None:
    """Render a document's chunks from a ``GET /documents/{id}/chunks`` payload."""
    rows = chunk_rows(payload)
    if not rows:
        st.info("This document has no chunks to display.")
        return
    st.dataframe(_display_rows(rows, _CHUNK_LABELS), hide_index=True)


def render_passages_table(passages: Sequence[Mapping[str, Any]]) -> None:
    """Render passages returned by the query endpoint."""
    rows = passage_rows(passages)
    if not rows:
        st.info("No passages to display for this query.")
        return
    st.dataframe(_display_rows(rows, _PASSAGE_LABELS), hide_index=True)
