"""Row builders and Streamlit table wrappers for ACWM data.

The pure ``*_rows`` helpers return plain dictionaries keyed by the backend
field names (``doc_id``, ``filename``, ...) and never raise on empty or
malformed payloads.  Rendering helpers rename columns for display only.
"""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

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

_ASSEMBLED_LABELS: Dict[str, str] = {
    "document_position": "Document position",
    "chunk_id": "Chunk ID",
    "doc_filename": "Filename",
    "page_num": "Page",
    "selection_rank": "Selection rank",
    "resolved": "Passage returned",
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


def _as_float(value: Any) -> Optional[float]:
    """Return *value* as a finite ``float``, or ``None`` (never raises)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def pluralize(count: Any, noun: str, plural: Optional[str] = None) -> str:
    """Return ``"1 document"`` / ``"3 documents"`` with correct pluralization."""
    number = _as_int(count)
    if isinstance(number, bool) or not isinstance(number, int):
        number = 0
    if number < 0:
        number = 0
    word = str(noun)
    if number != 1:
        word = str(plural) if plural is not None else word + "s"
    return "{0} {1}".format(number, word)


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
                # Additive Phase-8 corpus telemetry fields (raw values, may be
                # absent on older backend payloads).
                "total_tokens": _as_int(document.get("total_tokens")),
                "avg_chunk_tokens": document.get("avg_chunk_tokens"),
                "size_bytes": _as_int(document.get("size_bytes")),
                "file_type": _as_text(document.get("file_type")),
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


def assembled_passage_rows(
    passages: Sequence[Mapping[str, Any]],
    passage_ids: Sequence[str],
) -> List[Dict[str, Any]]:
    """Join ``assembled_passage_ids`` to ``assembled_passages``, in id order.

    ``assembled_passage_ids`` is the backend's source of truth for Stage-8
    document order, so the rows follow it exactly — even when the passage
    objects arrive in a different (e.g. selection) order or are duplicated.
    An id without a matching passage is kept as a row with ``resolved=False``
    so a backend inconsistency is surfaced instead of silently dropped.
    """
    if not isinstance(passage_ids, (list, tuple)):
        return []

    by_id: Dict[str, Mapping[str, Any]] = {}
    if isinstance(passages, (list, tuple)):
        for passage in passages:
            if not isinstance(passage, Mapping):
                continue
            chunk_id = _as_text(passage.get("chunk_id"))
            if chunk_id and chunk_id not in by_id:
                by_id[chunk_id] = passage

    rows: List[Dict[str, Any]] = []
    for position, raw_id in enumerate(passage_ids, start=1):
        chunk_id = _as_text(raw_id)
        passage = by_id.get(chunk_id)
        if passage is None:
            rows.append(
                {
                    "document_position": position,
                    "chunk_id": chunk_id,
                    "doc_filename": "",
                    "page_num": None,
                    "selection_rank": None,
                    "resolved": False,
                    "text": "",
                }
            )
            continue
        rows.append(
            {
                "document_position": position,
                "chunk_id": chunk_id,
                "doc_filename": _as_text(passage.get("doc_filename")),
                "page_num": passage.get("page_num"),
                "selection_rank": passage.get("selection_rank"),
                "resolved": True,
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


def _trim_decimal(text: str) -> str:
    """Strip trailing zeros after a decimal point (``420.0`` -> ``420``)."""
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _format_bytes(value: Any) -> str:
    """Format a byte count as ``420 KB`` / ``12.3 KB`` / ``1.5 MB``."""
    size = _as_float(value)
    if size is None or size < 0:
        return ""
    if size < 1024:
        return "{0:.0f} B".format(size)
    kb = size / 1024.0
    if kb < 1024:
        return _trim_decimal("{0:.1f}".format(kb)) + " KB"
    return _trim_decimal("{0:.1f}".format(kb / 1024.0)) + " MB"


def _format_upload_time(value: Any) -> str:
    """Render an ISO upload timestamp as ``YYYY-MM-DD HH:MM UTC``.

    An unparsable timestamp is shown verbatim (never replaced with a made-up
    date); a missing value renders ``—``.
    """
    text = _as_text(value).strip()
    if not text:
        return "—"
    candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        return text
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    try:
        parsed = parsed.astimezone(timezone.utc)
    except (OverflowError, OSError, ValueError):  # pragma: no cover - exotic
        return text
    return parsed.strftime("%Y-%m-%d %H:%M UTC")


def _dash_text(value: Any) -> str:
    """Return escaped display text for *value*, or ``—`` when missing."""
    if value is None:
        return "—"
    text = str(value).strip()
    return escape(text) if text else "—"


def _format_tokens(value: Any) -> str:
    """Format a per-document token total with thousands separators."""
    number = _as_float(value)
    if number is None or number < 0:
        return "—"
    return "{0:,}".format(int(round(number)))


def _format_avg_chunk(value: Any) -> str:
    """Format the mean chunk size in tokens (one decimal), ``—`` if absent."""
    number = _as_float(value)
    if number is None or number <= 0:
        return "—"
    return "{0:.1f}".format(number)


def _format_size_type(size_bytes: Any, file_type: Any) -> str:
    """Format the ``PDF · 420 KB`` column; ``—`` when the size is missing."""
    size_text = _format_bytes(size_bytes)
    if not size_text:
        return "—"
    type_text = str(file_type or "").strip()
    if type_text:
        return "{type} · {size}".format(
            type=escape(type_text), size=escape(size_text)
        )
    return escape(size_text)


def render_documents_table(payload: Mapping[str, Any]) -> None:
    """Render the document list from a ``GET /documents`` payload."""
    rows = document_rows(payload)
    if not rows:
        st.info("No documents are indexed yet. Upload a document to get started.")
        return

    headers: Tuple[str, ...] = (
        "Document ID",
        "Filename",
        "Pages",
        "Chunks",
        "Tokens",
        "Avg Chunk",
        "Size / Type",
        "Uploaded",
    )
    body: List[str] = []
    for row in rows:
        doc_id = str(row.get("doc_id") or "")
        short_id = doc_id[:8] if doc_id else ""
        id_cell = (
            '<code class="acwm-mono" title="{full}">{short}</code>'.format(
                full=escape(doc_id), short=escape(short_id or "—")
            )
        )
        uploaded = _format_upload_time(row.get("upload_time"))
        body.append(
            "<tr>"
            "<td>{id}</td>"
            "<td>{filename}</td>"
            "<td>{pages}</td>"
            "<td>{chunks}</td>"
            "<td>{tokens}</td>"
            "<td>{avg}</td>"
            "<td>{size_type}</td>"
            "<td><code class=\"acwm-mono\">{uploaded}</code></td>"
            "</tr>".format(
                id=id_cell,
                filename=_dash_text(row.get("filename")),
                pages=_dash_text(row.get("num_pages")),
                chunks=_dash_text(row.get("num_chunks")),
                tokens=escape(_format_tokens(row.get("total_tokens"))),
                avg=escape(_format_avg_chunk(row.get("avg_chunk_tokens"))),
                size_type=_format_size_type(
                    row.get("size_bytes"), row.get("file_type")
                ),
                uploaded=escape(uploaded),
            )
        )

    head = "".join("<th>{label}</th>".format(label=escape(label)) for label in headers)
    st.markdown(
        '<div class="acwm-table-wrap">'
        '<table class="acwm-doc-table acwm-table">'
        "<thead><tr>{head}</tr></thead>"
        "<tbody>{body}</tbody>"
        "</table></div>".format(head=head, body="".join(body)),
        unsafe_allow_html=True,
    )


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


def render_assembled_passages_table(
    passages: Sequence[Mapping[str, Any]],
    passage_ids: Sequence[str],
) -> None:
    """Render the final assembled context in Stage-8 document order."""
    rows = assembled_passage_rows(passages, passage_ids)
    if not rows:
        st.info(
            "The backend did not report a final assembled context for this query."
        )
        return

    unresolved = [row["chunk_id"] for row in rows if not row.get("resolved")]
    if unresolved:
        st.warning(
            "assembled_passage_ids references chunk id(s) that are missing from "
            "assembled_passages: {ids}. Those rows are shown without document "
            "metadata instead of being dropped.".format(
                ids=", ".join(str(chunk_id) for chunk_id in unresolved)
            )
        )

    st.dataframe(_display_rows(rows, _ASSEMBLED_LABELS), hide_index=True)


# ── Per-chunk scoring anatomy (Inspection page) ────────────────────
#: Exact column headers of the per-chunk scoring table.
SCORING_COLUMNS: Tuple[str, ...] = (
    "Chunk",
    "Doc",
    "Pos",
    "Page",
    "Sim_sem",
    "Lex",
    "Info",
    "Score",
    "MMR Marginal Gain",
    "Selection Status",
    "Tokens (Before → After)",
)

def _mapping_rows(value: Any) -> List[Mapping[str, Any]]:
    """Return the mapping items of *value* (a sequence), else ``[]``."""
    if not isinstance(value, (list, tuple)):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _chunk_id(row: Mapping[str, Any]) -> str:
    """Return the chunk id of *row* as a stripped string."""
    return _as_text(row.get("chunk_id")).strip()


def _first_token(*rows: Optional[Mapping[str, Any]]) -> Optional[int]:
    """Return the first reported ``token_count`` among *rows*."""
    for row in rows:
        if isinstance(row, Mapping):
            value = _as_int(row.get("token_count"))
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return None


def _score_cell(value: Any, decimals: int) -> str:
    """Format a score to *decimals* places, or ``—`` when not reported."""
    number = _as_float(value)
    if number is None:
        return "—"
    return "{0:.{1}f}".format(number, decimals)


def _position_cell(value: Any) -> str:
    """Format an integer position, or ``—`` when not reported."""
    number = _as_float(value)
    if number is None:
        return "—"
    return str(int(round(number)))


def _doc_cell(*rows: Optional[Mapping[str, Any]]) -> str:
    """Return a short (8-char) document id, else the filename, else ``—``."""
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        doc_id = _as_text(row.get("doc_id")).strip()
        if doc_id:
            return doc_id[:8]
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        filename = _as_text(row.get("doc_filename")).strip()
        if filename:
            return filename
    return "—"


def _token_arrow(before: Optional[int], after: Optional[int]) -> str:
    """Render ``<before> → <after>`` with ``—`` for unreported counts."""
    if before is None and after is None:
        return "—"
    left = "—" if before is None else str(before)
    right = "—" if after is None else str(after)
    return "{0} → {1}".format(left, right)


def _status_cell(
    in_selected: bool,
    in_assembled: bool,
    uses_mmr: bool,
    uses_compression: bool,
    compression_triggered: bool,
    before: Optional[int],
    after: Optional[int],
    budget_halt: bool,
) -> str:
    """Return the honest selection status of one candidate chunk."""
    if in_assembled:
        if (
            compression_triggered
            and uses_compression
            and before is not None
            and after is not None
            and after < before
        ):
            return "Selected · Compressed"
        return "Selected"
    if in_selected:
        if uses_compression:
            return "Dropped in Compression"
        return "Not Selected"
    if uses_mmr:
        return "Pruned by MMR (budget stop)" if budget_halt else "Pruned by MMR"
    return "Not Selected"


def scoring_rows(
    candidates: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    assembled_passages: Sequence[Mapping[str, Any]],
    flags: Mapping[str, Any],
    compression_triggered: bool = False,
    budget_halt: bool = False,
) -> List[Dict[str, Any]]:
    """Build the per-chunk scoring-anatomy rows for one trace.

    The row universe is the union of ``candidates``, ``selected_passages`` and
    ``assembled_passages`` (deduplicated by ``chunk_id`` keeping the first
    occurrence, preserving candidate order).  A metric the backend did not
    report renders ``—`` instead of a fabricated zero.
    """
    flag_map: Mapping[str, Any] = flags if isinstance(flags, Mapping) else {}
    uses_mmr = bool(flag_map.get("uses_mmr"))
    uses_compression = bool(flag_map.get("uses_compression"))

    cand_rows = _mapping_rows(candidates)
    sel_rows = _mapping_rows(selected)
    asm_rows = _mapping_rows(assembled_passages)

    def index_by_id(rows: List[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
        index: Dict[str, Mapping[str, Any]] = {}
        for row in rows:
            cid = _chunk_id(row)
            if cid and cid not in index:
                index[cid] = row
        return index

    sel_index = index_by_id(sel_rows)
    asm_index = index_by_id(asm_rows)

    universe: List[Tuple[str, Mapping[str, Any]]] = []
    seen: Set[str] = set()
    for row in cand_rows + sel_rows + asm_rows:
        cid = _chunk_id(row)
        key = cid if cid else "row-{0}".format(len(universe))
        if key in seen:
            continue
        seen.add(key)
        universe.append((cid, row))

    rows: List[Dict[str, Any]] = []
    for cid, base in universe:
        sel = sel_index.get(cid) if cid else None
        asm = asm_index.get(cid) if cid else None
        cand = base if base is not None else None
        # Prefer the candidate metadata, then the selected/assembled views.
        ordered_rows: List[Mapping[str, Any]] = [
            row for row in (cand, sel, asm) if isinstance(row, Mapping)
        ]

        def first_value(key: str) -> Any:
            for row in ordered_rows:
                value = row.get(key)
                if value is not None:
                    return value
            return None

        before = _first_token(sel, cand)
        after = _first_token(asm) if asm is not None else None
        mmr_value = None
        for row in (sel, cand, asm):
            if isinstance(row, Mapping) and row.get("mmr_score") is not None:
                mmr_value = row.get("mmr_score")
                break

        status = _status_cell(
            in_selected=sel is not None,
            in_assembled=asm is not None,
            uses_mmr=uses_mmr,
            uses_compression=uses_compression,
            compression_triggered=bool(compression_triggered),
            before=before,
            after=after,
            budget_halt=bool(budget_halt),
        )
        rows.append(
            {
                "Chunk": cid or "—",
                "Doc": _doc_cell(cand, sel, asm),
                "Pos": _position_cell(first_value("position")),
                "Page": _position_cell(first_value("page_num")),
                "Sim_sem": _score_cell(first_value("semantic_score"), 4),
                "Lex": _score_cell(first_value("lexical_score"), 4),
                "Info": _score_cell(first_value("informativeness"), 4),
                "Score": _score_cell(first_value("hybrid_score"), 4),
                "MMR Marginal Gain": _score_cell(mmr_value, 3),
                "Selection Status": status,
                "Tokens (Before → After)": _token_arrow(before, after),
            }
        )
    return rows


def render_scoring_table(
    candidates: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    assembled_passages: Sequence[Mapping[str, Any]],
    flags: Mapping[str, Any],
    compression_triggered: bool = False,
    budget_halt: bool = False,
) -> None:
    """Render the per-chunk scoring anatomy as an HTML table."""
    rows = scoring_rows(
        candidates,
        selected,
        assembled_passages,
        flags,
        compression_triggered=compression_triggered,
        budget_halt=budget_halt,
    )
    if not rows:
        st.caption("No per-chunk scores were reported for this trace.")
        return

    head = "".join(
        "<th>{0}</th>".format(escape(column)) for column in SCORING_COLUMNS
    )
    body: List[str] = []
    for row in rows:
        cells: List[str] = []
        for column in SCORING_COLUMNS:
            value = row.get(column)
            text = escape("—" if value is None or str(value) == "" else str(value))
            if column in ("Chunk", "Doc"):
                cells.append('<td><code class="acwm-mono">{0}</code></td>'.format(text))
            else:
                cells.append("<td>{0}</td>".format(text))
        body.append("<tr>" + "".join(cells) + "</tr>")

    st.markdown(
        '<div class="acwm-table-wrap">'
        '<table class="acwm-scoring-table acwm-table">'
        "<thead><tr>{head}</tr></thead>"
        "<tbody>{body}</tbody>"
        "</table></div>".format(head=head, body="".join(body)),
        unsafe_allow_html=True,
    )


def render_assembled_provenance(
    assembled_passages: Sequence[Mapping[str, Any]],
    assembled_ids: Sequence[str],
    candidates: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    compression_triggered: bool = False,
    uses_compression: bool = False,
) -> None:
    """Render final assembled passages as compact provenance cards.

    Each card shows document/position/page provenance, the retained or
    compressed badge, the post-assembly token count and an excerpt.  A
    passage is only labelled ``Compressed`` when compression actually ran,
    the method uses compression and the measured token count decreased.
    """
    asm_rows = _mapping_rows(assembled_passages)
    by_id: Dict[str, Mapping[str, Any]] = {}
    for row in asm_rows:
        cid = _chunk_id(row)
        if cid and cid not in by_id:
            by_id[cid] = row

    ordered: List[Mapping[str, Any]] = []
    seen_ids: Set[int] = set()
    if isinstance(assembled_ids, (list, tuple)) and assembled_ids:
        for raw_id in assembled_ids:
            cid = _as_text(raw_id).strip()
            row = by_id.get(cid)
            if row is None:
                continue
            ordered.append(row)
            seen_ids.add(id(row))
    for row in asm_rows:
        if id(row) not in seen_ids:
            ordered.append(row)
    if not ordered:
        return

    before_tokens: Dict[str, Optional[int]] = {}
    for row in _mapping_rows(selected) + _mapping_rows(candidates):
        cid = _chunk_id(row)
        if not cid or cid in before_tokens:
            continue
        before_tokens[cid] = _first_token(row)

    cards: List[str] = []
    for index, row in enumerate(ordered, start=1):
        cid = _chunk_id(row)
        before = before_tokens.get(cid) if cid else None
        after = _first_token(row)
        compressed = bool(
            compression_triggered
            and uses_compression
            and before is not None
            and after is not None
            and after < before
        )

        doc_id = _as_text(row.get("doc_id")).strip()
        short_doc = doc_id[:8] if doc_id else "—"
        position_value = row.get("position")
        position_text = (
            _position_cell(position_value)
            if position_value is not None
            else str(index)
        )
        page_text = _position_cell(row.get("page_num"))
        badge = "Compressed" if compressed else "Retained"
        badge_class = "acwm-badge-compressed" if compressed else "acwm-badge-retained"
        card_class = "acwm-passage-card acwm-provenance-card"
        if compressed:
            card_class += " acwm-passage-compressed"

        tokens_text = "—" if after is None else "{0} tok".format(after)
        excerpt = _as_text(row.get("text")).strip()
        if len(excerpt) > 200:
            excerpt = excerpt[:199].rstrip() + "…"
        excerpt_html = escape(excerpt) if excerpt else "—"
        meta = "doc_id {doc} · chunk position {pos} · page {page}".format(
            doc=short_doc, pos=position_text, page=page_text
        )

        cards.append(
            '<div class="{card}">'
            '<div class="acwm-prov-head">'
            '<code class="acwm-mono acwm-prov-chunk">{chunk}</code>'
            '<span class="acwm-badge {badge_cls}">{badge}</span>'
            '<span class="acwm-prov-tokens">{tokens}</span>'
            "</div>"
            '<div class="acwm-prov-meta">{meta}</div>'
            '<div class="acwm-prov-text">{excerpt}</div>'
            "</div>".format(
                card=card_class,
                chunk=escape(cid or "—"),
                badge_cls=badge_class,
                badge=escape(badge),
                tokens=escape(tokens_text),
                meta=escape(meta),
                excerpt=excerpt_html,
            )
        )

    st.markdown(
        '<div class="acwm-provenance-list">' + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )
