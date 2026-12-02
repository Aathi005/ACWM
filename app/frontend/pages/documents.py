"""Documents page: upload, inspect, delete and re-index the corpus."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping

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
    render_chunks_table,
    render_documents_table,
)

_UPLOADER_TYPES: List[str] = ["pdf", "docx", "txt", "md"]
_FLASH_KEY = "acwm_flash_messages"
_UPLOAD_REPORT_KEY = "acwm_upload_report"
_DOCUMENT_WIDGET_KEYS = ("doc_delete_select", "doc_chunks_select", "doc_delete_confirm")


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


def _render_upload_report() -> None:
    """Render and clear the per-file upload report."""
    rows = st.session_state.get(_UPLOAD_REPORT_KEY)
    if not isinstance(rows, list) or not rows:
        return
    del st.session_state[_UPLOAD_REPORT_KEY]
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


def _render_corpus(client: ACWMClient, offline: bool) -> None:
    """List indexed documents, allow deletion and show chunks."""
    st.subheader("Indexed documents")
    result = client.list_documents()
    if not result.ok:
        if offline:
            st.caption("The document index is unavailable while the backend is offline.")
        else:
            render_error(result)
        return

    payload = result.data if isinstance(result.data, Mapping) else {}
    rows = document_rows(payload)
    if not rows:
        st.info(
            "No documents are indexed yet. Upload a PDF, DOCX, TXT or MD file above "
            "to build the corpus."
        )
        return

    st.caption(
        "{docs} document(s) · {chunks} chunk(s) indexed".format(
            docs=payload.get("total_documents", len(rows)),
            chunks=payload.get("total_chunks", 0),
        )
    )
    render_documents_table(payload)

    labels: Dict[str, str] = {}
    for row in rows:
        doc_id = str(row.get("doc_id") or "")
        if not doc_id:
            continue
        label = "{name} ({doc_id})".format(
            name=row.get("filename") or "document", doc_id=doc_id[:8]
        )
        labels[label] = doc_id

    if not labels:
        st.warning("The backend reported documents without identifiers; they cannot be selected.")
        return

    st.markdown("**Inspect chunks**")
    chunk_label = st.selectbox(
        "Document to inspect",
        list(labels.keys()),
        key="doc_chunks_select",
    )
    chunk_result = client.document_chunks(labels[chunk_label])
    if chunk_result.ok:
        chunk_payload = chunk_result.data if isinstance(chunk_result.data, Mapping) else {}
        st.caption(
            "{count} chunk(s) for {name}".format(
                count=chunk_payload.get("num_chunks", 0),
                name=chunk_payload.get("filename") or chunk_label,
            )
        )
        render_chunks_table(chunk_payload)
    else:
        render_error(chunk_result)

    st.markdown("**Delete a document**")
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
        with st.spinner("Removing the document…"):
            delete_result = client.delete_document(labels[delete_label])
        if delete_result.ok:
            _clear_document_widgets()
            _flash("Document removed and the index was rebuilt.")
            st.rerun()
        else:
            render_error(delete_result)


def _render_maintenance(client: ACWMClient) -> None:
    """Offer a manual retrieval-index rebuild."""
    st.subheader("Index maintenance")
    if st.button("Rebuild retrieval index", key="rebuild_index_button"):
        with st.spinner("Rebuilding the retrieval index…"):
            result = client.rebuild_index()
        if result.ok:
            payload = result.data if isinstance(result.data, Mapping) else {}
            st.success(str(payload.get("message") or "Index rebuilt."))
            st.caption(
                "{docs} document(s) · {chunks} chunk(s) indexed".format(
                    docs=payload.get("documents_indexed", 0),
                    chunks=payload.get("total_chunks", 0),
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
    _render_corpus(client, offline)

    st.divider()
    _render_maintenance(client)


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
