"""Documents page: upload, inspect, delete and re-index the corpus."""

from __future__ import annotations

import sys
from html import escape as _escape_html
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import (  # noqa: E402
    ACWMClient,
    SUPPORTED_UPLOAD_EXTENSIONS,
    get_client,
    is_supported_upload,
)
from app.frontend.components.layout import render_error, render_page_header  # noqa: E402
from app.frontend.components.status import render_offline_banner  # noqa: E402
from app.frontend.components.tables import (  # noqa: E402
    document_rows,
    pluralize,
    render_chunks_table,
    render_documents_table,
)

_UPLOADER_TYPES: List[str] = ["pdf", "docx", "txt", "md"]
_FLASH_KEY = "acwm_flash_messages"
_UPLOAD_REPORT_KEY = "acwm_upload_report"
_UPLOAD_TIMING_KEY = "acwm_upload_timing"
_DOCUMENT_WIDGET_KEYS = ("doc_delete_select", "doc_chunks_select", "doc_delete_confirm")

#: Timing keys reported by ``POST /documents/upload`` per file.
_TIMING_STAGE_KEYS: Tuple[Tuple[str, str], ...] = (
    ("Parse", "parse_ms"),
    ("Chunk", "chunk_ms"),
    ("Embed", "embed_ms"),
    ("FAISS upsert", "faiss_upsert_ms"),
)


def _flash(message: str) -> None:
    """Queue a success message that survives the next ``st.rerun()``."""
    messages = st.session_state.get(_FLASH_KEY)
    if not isinstance(messages, list):
        messages = []
    messages.append(str(message))
    st.session_state[_FLASH_KEY] = messages


def _render_flashes() -> None:
    """Show and clear queued success messages."""
    messages = st.session_state.get(_FLASH_KEY)
    if not isinstance(messages, list) or not messages:
        return
    del st.session_state[_FLASH_KEY]
    for message in messages:
        st.success(str(message))


def _clear_document_widgets() -> None:
    """Forget document selectors so removed ids cannot be referenced."""
    for key in _DOCUMENT_WIDGET_KEYS:
        try:
            del st.session_state[key]
        except KeyError:
            continue


def _finite_number(value: Any) -> Optional[float]:
    """Return *value* as a finite float, or ``None`` (never raises)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _int_value(value: Any) -> Optional[int]:
    """Return *value* as an ``int``, or ``None`` when not numeric."""
    number = _finite_number(value)
    if number is None:
        return None
    return int(round(number))


def _upload_message(result_data: Any) -> str:
    """Summarise a successful upload response without inventing values."""
    entries = result_data if isinstance(result_data, list) else []
    messages: List[str] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        text = str(entry.get("message") or "").strip()
        if text:
            messages.append(text)
    return " ".join(messages) or "Upload request completed."


def _upload_any_success(result_data: Any) -> bool:
    """Return ``True`` when at least one uploaded file received a document id."""
    entries = result_data if isinstance(result_data, list) else []
    for entry in entries:
        if isinstance(entry, Mapping) and str(entry.get("doc_id") or "").strip():
            return True
    return False


def _collect_stage_timings(result_data: Any) -> Tuple[Dict[str, Optional[float]], int]:
    """Collect per-file ``stage_timings`` for one successful upload request.

    ``parse_ms``/``chunk_ms`` cover each individual file, while
    ``embed_ms``/``faiss_upsert_ms``/``index_build_ms`` cover the shared corpus
    index rebuild and are taken from the entry that reports
    ``index_rebuilt=True``.  Nothing is estimated when the backend omits them.
    """
    entries = result_data if isinstance(result_data, list) else []
    parse_total = 0.0
    chunk_total = 0.0
    has_parse = False
    has_chunk = False
    rebuild: Dict[str, Optional[float]] = {}
    success_count = 0
    rebuild_captured = False

    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        if not str(entry.get("doc_id") or "").strip():
            continue
        success_count += 1
        timings = entry.get("stage_timings")
        if not isinstance(timings, Mapping):
            continue
        parse_ms = _finite_number(timings.get("parse_ms"))
        if parse_ms is not None:
            parse_total += parse_ms
            has_parse = True
        chunk_ms = _finite_number(timings.get("chunk_ms"))
        if chunk_ms is not None:
            chunk_total += chunk_ms
            has_chunk = True
        if not rebuild_captured and (
            bool(entry.get("index_rebuilt")) or bool(timings.get("index_rebuilt"))
        ):
            rebuild_captured = True
            for key in ("embed_ms", "faiss_upsert_ms", "index_build_ms"):
                value = _finite_number(timings.get(key))
                if value is not None:
                    rebuild[key] = value

    collected: Dict[str, Optional[float]] = {}
    if has_parse:
        collected["parse_ms"] = parse_total
    if has_chunk:
        collected["chunk_ms"] = chunk_total
    for key, value in rebuild.items():
        collected[key] = value
    collected["file_count"] = success_count  # type: ignore[assignment]
    return collected, success_count


def _record_upload_timing(result_data: Any) -> None:
    """Merge one successful upload request's stage timings into session state."""
    collected, _count = _collect_stage_timings(result_data)
    measured_keys = [key for key, _label in _TIMING_STAGE_KEYS if key in collected]
    if "index_build_ms" in collected:
        measured_keys.append("index_build_ms")
    if not measured_keys:
        return

    previous = st.session_state.get(_UPLOAD_TIMING_KEY)
    timing: Dict[str, Any] = dict(previous) if isinstance(previous, Mapping) else {}

    for key in ("parse_ms", "chunk_ms"):
        value = collected.get(key)
        if value is None:
            continue
        prior = _finite_number(timing.get(key))
        timing[key] = (prior or 0.0) + float(value)
    # Corpus index rebuild timings describe the shared index, so the latest
    # measured rebuild replaces the previous one instead of being summed.
    for key in ("embed_ms", "faiss_upsert_ms", "index_build_ms"):
        value = collected.get(key)
        if value is not None:
            timing[key] = float(value)
    prior_files = _int_value(timing.get("file_count")) or 0
    timing["file_count"] = prior_files + int(collected.get("file_count") or 0)

    index_build = _finite_number(timing.get("index_build_ms"))
    if index_build is not None:
        timing["total_ms"] = index_build
    else:
        parts = [
            _finite_number(timing.get(key))
            for key in ("parse_ms", "chunk_ms", "embed_ms", "faiss_upsert_ms")
        ]
        available = [part for part in parts if part is not None]
        if available:
            timing["total_ms"] = sum(available)
    st.session_state[_UPLOAD_TIMING_KEY] = timing


def _upload_timing_html(timing: Mapping[str, Any]) -> str:
    """Render the compact upload stage timing strip, or ``""`` when empty."""
    segments: List[str] = []
    for label, key in _TIMING_STAGE_KEYS:
        value = _finite_number(timing.get(key))
        if value is None:
            continue
        segments.append("{label} {value:.1f} ms".format(label=label, value=value))
    if not segments:
        return ""
    text = " → ".join(segments)
    total = _finite_number(timing.get("total_ms"))
    if total is not None:
        text = "{text} · {total:.1f} ms total".format(text=text, total=total)
    return '<div class="acwm-inline-config acwm-upload-timing">{text}</div>'.format(
        text=_escape_html(text)
    )


def _render_upload_report() -> None:
    """Render and clear the per-file upload report (plus stage timing strip)."""
    rows = st.session_state.get(_UPLOAD_REPORT_KEY)
    if not isinstance(rows, list) or not rows:
        return
    del st.session_state[_UPLOAD_REPORT_KEY]

    timing: Any = None
    try:
        if _UPLOAD_TIMING_KEY in st.session_state:
            timing = st.session_state[_UPLOAD_TIMING_KEY]
            del st.session_state[_UPLOAD_TIMING_KEY]
    except Exception:  # noqa: BLE001 - session-state doubles may be picky
        timing = None

    if isinstance(timing, Mapping):
        timing_html = _upload_timing_html(timing)
        if timing_html:
            st.markdown(timing_html, unsafe_allow_html=True)
            file_count = _int_value(timing.get("file_count"))
            if file_count is not None and file_count > 1:
                st.caption(
                    "Parse/Chunk summed across {count} files · Embed/FAISS cover "
                    "the corpus index rebuild".format(count=file_count)
                )

    st.caption("Per-file upload results")
    st.dataframe(rows, hide_index=True)


def _handle_uploads(client: ACWMClient, files: List[Any]) -> None:
    """Upload every file in its own HTTP request and record each outcome."""
    rows: List[Dict[str, Any]] = []
    any_success = False

    for uploaded in files:
        filename = str(getattr(uploaded, "name", "") or "")
        if not is_supported_upload(filename):
            rows.append(
                {
                    "File": filename or "<unnamed>",
                    "Status": "Skipped",
                    "Message": (
                        "Unsupported file type. Allowed types: {allowed}.".format(
                            allowed=", ".join(SUPPORTED_UPLOAD_EXTENSIONS)
                        )
                    ),
                }
            )
            continue

        try:
            content = uploaded.getvalue()
        except Exception:  # noqa: BLE001 - unreadable upload is a per-file error
            rows.append(
                {
                    "File": filename,
                    "Status": "Failed",
                    "Message": "The uploaded file could not be read in the browser session.",
                }
            )
            continue

        result = client.upload_document(filename, content)
        if result.ok:
            succeeded = _upload_any_success(result.data)
            any_success = any_success or succeeded
            if succeeded:
                _record_upload_timing(result.data)
            rows.append(
                {
                    "File": filename,
                    "Status": "Uploaded" if succeeded else "No new document",
                    "Message": _upload_message(result.data),
                }
            )
        else:
            rows.append(
                {
                    "File": filename,
                    "Status": "Failed",
                    "Message": result.error_text(),
                }
            )

    st.session_state[_UPLOAD_REPORT_KEY] = rows
    if any_success:
        _flash("Upload finished; the corpus and index were refreshed.")
        st.rerun()
    _render_upload_report()


def _load_settings(client: ACWMClient) -> Optional[Mapping[str, Any]]:
    """Fetch ``GET /settings`` defensively; ``None`` when unavailable."""
    getter = getattr(client, "get_settings", None)
    if not callable(getter):
        return None
    try:
        result = getter()
    except Exception:  # noqa: BLE001 - a fake/offline client must not crash the page
        return None
    if result is None or not getattr(result, "ok", False):
        return None
    data = getattr(result, "data", None)
    return data if isinstance(data, Mapping) else None


def _inline_config_html(settings: Mapping[str, Any]) -> str:
    """Return the muted inline upload-config strip, or ``""`` when empty."""
    parts: List[str] = []
    chunk_size = settings.get("chunk_size")
    if chunk_size is not None and str(chunk_size).strip():
        parts.append(
            "Chunk: <code>{value}</code> tok".format(
                value=_escape_html(str(chunk_size).strip())
            )
        )
    overlap = settings.get("chunk_overlap")
    if overlap is not None and str(overlap).strip():
        parts.append(
            "Overlap: <code>{value}</code>".format(
                value=_escape_html(str(overlap).strip())
            )
        )
    model = str(settings.get("embedding_model") or "").strip()
    if model:
        parts.append(
            "Embedder: <code>{value}</code>".format(value=_escape_html(model))
        )
    if not parts:
        return ""
    separator = '<span class="acwm-telemetry-sep"> · </span>'
    return '<div class="acwm-inline-config">{content}</div>'.format(
        content=separator.join(parts)
    )


def _load_corpus(
    client: ACWMClient, offline: bool
) -> Tuple[Optional[Mapping[str, Any]], List[Dict[str, Any]], Dict[str, str]]:
    """Fetch the document list and build the selector labels.

    Returns ``(payload, rows, labels)``; ``payload`` is ``None`` when the list
    is unavailable, empty or unreadable (the reason is rendered here).
    """
    result = client.list_documents()
    if not result.ok:
        if offline:
            st.caption("The document index is unavailable while the backend is offline.")
        else:
            render_error(result)
        return None, [], {}

    payload = result.data if isinstance(result.data, Mapping) else {}
    rows = document_rows(payload)
    if not rows:
        st.info(
            "No documents are indexed yet. Upload a PDF, DOCX, TXT or MD file "
            "above to build the corpus."
        )
        return None, [], {}

    labels: Dict[str, str] = {}
    for row in rows:
        doc_id = str(row.get("doc_id") or "")
        if not doc_id:
            continue
        label = "{name} ({doc_id})".format(
            name=row.get("filename") or "document", doc_id=doc_id[:8]
        )
        labels[label] = doc_id
    return payload, rows, labels


def _telemetry_html(payload: Mapping[str, Any], rows: List[Dict[str, Any]]) -> Tuple[str, bool]:
    """Build the corpus telemetry bar; also report the lazy-index hint."""
    total_documents = payload.get("total_documents", len(rows))
    total_chunks = payload.get("total_chunks", 0)
    items: List[str] = [
        pluralize(total_documents, "document"),
        pluralize(total_chunks, "chunk"),
    ]

    tokens = _int_value(payload.get("total_indexed_tokens"))
    if tokens is not None:
        items.append("{count:,} indexed tokens".format(count=tokens))

    index_vectors = _int_value(payload.get("index_vectors"))
    if index_vectors is not None:
        items.append("{count:,} vectors".format(count=index_vectors))

    dim = str(payload.get("embedding_dim") or "").strip()
    if dim:
        items.append(dim)

    chunks_int = _int_value(total_chunks) or 0
    lazy_index_hint = (
        index_vectors is not None and index_vectors == 0 and chunks_int > 0
    )

    body = '<span class="acwm-telemetry-sep"> · </span>'.join(
        '<span class="acwm-telemetry-item">{text}</span>'.format(
            text=_escape_html(item)
        )
        for item in items
    )
    return '<div class="acwm-telemetry-bar">{body}</div>'.format(body=body), lazy_index_hint


def _render_documents_list(
    payload: Mapping[str, Any], rows: List[Dict[str, Any]]
) -> None:
    """Render the indexed-document telemetry bar and table."""
    bar_html, lazy_index_hint = _telemetry_html(payload, rows)
    st.markdown(bar_html, unsafe_allow_html=True)
    if lazy_index_hint:
        st.caption(
            "Vector index is built lazily on the first upload rebuild or query."
        )
    render_documents_table(payload)


def _render_inspect(client: ACWMClient, labels: Mapping[str, str]) -> None:
    """Render the chunk inspector for one indexed document."""
    if not labels:
        st.warning(
            "The backend reported documents without identifiers; they cannot be "
            "selected."
        )
        return
    chunk_label = st.selectbox(
        "Document to inspect",
        list(labels.keys()),
        key="doc_chunks_select",
    )
    doc_id = labels.get(chunk_label) if chunk_label is not None else None
    if doc_id is None:
        doc_id = next(iter(labels.values()))
    st.caption("Selected document id (full)")
    st.code(str(doc_id))
    chunk_result = client.document_chunks(doc_id)
    if chunk_result.ok:
        chunk_payload = (
            chunk_result.data if isinstance(chunk_result.data, Mapping) else {}
        )
        st.caption(
            "{count} for {name}".format(
                count=pluralize(chunk_payload.get("num_chunks", 0), "chunk"),
                name=chunk_payload.get("filename") or chunk_label,
            )
        )
        render_chunks_table(chunk_payload)
    else:
        render_error(chunk_result)


def _render_delete(client: ACWMClient, labels: Mapping[str, str]) -> None:
    """Render the confirmed delete flow for one indexed document."""
    if not labels:
        st.warning(
            "The backend reported documents without identifiers; they cannot be "
            "selected."
        )
        return
    delete_label = st.selectbox(
        "Document to delete",
        list(labels.keys()),
        key="doc_delete_select",
    )
    confirmed = st.checkbox(
        "I understand this removes the document and rebuilds the retrieval index.",
        key="doc_delete_confirm",
    )
    if st.button(
        "Delete selected document",
        disabled=not confirmed,
        key="doc_delete_button",
    ):
        target_id = labels.get(delete_label) if delete_label is not None else None
        if target_id is None:
            target_id = next(iter(labels.values()))
        with st.spinner("Removing the document…"):
            delete_result = client.delete_document(target_id)
        if delete_result.ok:
            _clear_document_widgets()
            _flash("Document removed and the index was rebuilt.")
            st.rerun()
        else:
            render_error(delete_result)


def _render_maintenance(client: ACWMClient) -> None:
    """Offer a manual retrieval-index rebuild."""
    st.caption("Rebuild the vector and lexical indexes from the stored corpus.")
    if st.button("Rebuild retrieval index", key="rebuild_index_button"):
        with st.spinner("Rebuilding the retrieval index…"):
            result = client.rebuild_index()
        if result.ok:
            payload = result.data if isinstance(result.data, Mapping) else {}
            st.success(str(payload.get("message") or "Index rebuilt."))
            st.caption(
                "{docs} · {chunks} indexed".format(
                    docs=pluralize(payload.get("documents_indexed", 0), "document"),
                    chunks=pluralize(payload.get("total_chunks", 0), "chunk"),
                )
            )
        else:
            render_error(result)


def render(client: ACWMClient) -> None:
    """Render the documents page."""
    render_page_header(
        "Documents",
        "Upload source files, inspect the chunks the retrieval index sees, and "
        "manage the corpus.",
    )

    _render_flashes()

    health_result = client.health()
    offline = not health_result.ok
    if offline:
        render_offline_banner(health_result)

    _render_upload_report()

    st.subheader("Upload documents")
    settings_data = _load_settings(client)
    if settings_data is not None:
        config_html = _inline_config_html(settings_data)
        if config_html:
            st.markdown(config_html, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Choose one or more files",
        type=_UPLOADER_TYPES,
        accept_multiple_files=True,
        help=(
            "Each file is uploaded separately. PDF, DOCX, TXT and MD are supported; "
            "a failing file does not stop the others."
        ),
    )
    upload_clicked = st.button(
        "Upload selected files",
        type="primary",
        disabled=not uploaded_files,
        key="upload_documents_button",
    )
    if upload_clicked and uploaded_files:
        with st.spinner("Uploading…"):
            _handle_uploads(client, list(uploaded_files))

    st.divider()

    payload, rows, labels = _load_corpus(client, offline)
    if payload is None:
        return

    tabs = st.tabs(
        ["Indexed documents", "Inspect chunks", "Corpus Maintenance"]
    )
    with tabs[0]:
        _render_documents_list(payload, rows)
    with tabs[1]:
        _render_inspect(client, labels)
    with tabs[2]:
        st.subheader("Delete a document")
        _render_delete(client, labels)
        st.divider()
        st.subheader("Rebuild retrieval index")
        _render_maintenance(client)


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
