"""Ask page: run a query through the ACWM pipeline and show the answer."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import ACWMClient, get_client  # noqa: E402
from app.frontend.components.charts import stage_latency_figure  # noqa: E402
from app.frontend.components.layout import (  # noqa: E402
    render_error,
    render_method_notice,
    render_mock_badge,
    render_page_header,
)
from app.frontend.components.status import render_offline_banner  # noqa: E402

#: Methods understood by the backend (only ACWM is wired in Phase 5).
METHOD_OPTIONS: Tuple[str, ...] = (
    "acwm",
    "fixed_topk",
    "full_context",
    "reranked",
    "fixed_compression",
)

LAST_QUERY_KEY = "acwm_last_query"

_KNOWN_SOURCE_KEYS = (
    "doc_filename",
    "filename",
    "source",
    "title",
    "page_num",
    "chunk_id",
    "text",
    "snippet",
    "content",
)


def _text(value: Any, fallback: str = "?") -> str:
    """Return *value* as display text."""
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


def _as_mapping(value: Any) -> Mapping[str, Any]:
    """Return *value* as a mapping, or an empty mapping."""
    return value if isinstance(value, Mapping) else {}


def render_sources(sources: Any) -> None:
    """Render answer sources defensively (entries may use arbitrary keys)."""
    st.subheader("Sources")
    if not isinstance(sources, (list, tuple)) or not sources:
        st.caption("The backend returned no source references for this answer.")
        return

    for index, source in enumerate(sources, 1):
        with st.expander("Source {index}".format(index=index)):
            if not isinstance(source, Mapping):
                st.write(str(source))
                continue

            label = (
                source.get("doc_filename")
                or source.get("filename")
                or source.get("source")
                or source.get("title")
            )
            if label:
                st.markdown("**{label}**".format(label=str(label)))
            if source.get("page_num") is not None:
                st.caption("Page {page}".format(page=source.get("page_num")))
            if source.get("chunk_id"):
                st.caption("Chunk {chunk}".format(chunk=source.get("chunk_id")))

            snippet = source.get("text") or source.get("snippet") or source.get("content")
            if snippet:
                st.write(str(snippet))

            extra = {
                key: value
                for key, value in source.items()
                if key not in _KNOWN_SOURCE_KEYS
            }
            if extra:
                st.write(extra)


def render_query_result(payload: Mapping[str, Any]) -> None:
    """Render a ``/query`` response payload."""
    analysis = _as_mapping(payload.get("query_analysis"))
    budget = _as_mapping(payload.get("budget_estimate"))
    compression = _as_mapping(payload.get("compression"))

    render_mock_badge(bool(payload.get("is_mock")))

    st.subheader("Answer")
    answer = payload.get("answer")
    if answer is None or not str(answer).strip():
        st.info(
            "No answer was generated. Generation may have been skipped, or the "
            "configured provider reported itself unavailable."
        )
    else:
        st.markdown(str(answer))

    columns = st.columns(4)
    columns[0].metric("Query type", _text(analysis.get("query_type")))
    columns[1].metric("Budget (tokens)", _text(budget.get("budget_tokens"), "—"))
    columns[2].metric("Context tokens", _text(payload.get("context_tokens"), "0"))
    columns[3].metric(
        "Compression", "Applied" if compression.get("was_compressed") else "Skipped"
    )

    if budget.get("reason"):
        st.caption("Budget rationale: {reason}".format(reason=str(budget.get("reason"))))

    st.subheader("Stage latencies")
    timing = payload.get("timing")
    st.plotly_chart(
        stage_latency_figure(timing if isinstance(timing, Mapping) else {}),
        use_container_width=True,
    )

    st.divider()
    render_sources(payload.get("sources"))

    st.caption(
        "Open the Inspection page for the candidate rankings, MMR selection and "
        "the final assembled context."
    )


def render(client: ACWMClient) -> None:
    """Render the ask page."""
    render_page_header(
        "Ask questions",
        "Run a question through the ACWM pipeline and inspect the grounded answer.",
    )

    health_result = client.health()
    offline = not health_result.ok
    if offline:
        render_offline_banner(health_result)
    else:
        health = health_result.data if isinstance(health_result.data, Mapping) else {}
        if int(health.get("documents_indexed") or 0) <= 0:
            st.info(
                "No documents are indexed yet. Upload a document on the Documents "
                "page before asking a question."
            )

    method = st.selectbox(
        "Method",
        list(METHOD_OPTIONS),
        index=0,
        help="Only ACWM is wired in Phase 5; baseline methods arrive in Phase 6.",
    )
    render_method_notice(method)

    skip_generation = st.checkbox(
        "Skip LLM generation (debug: return the assembled context only)",
        value=False,
    )

    submitted = False
    question = ""
    with st.form("acwm_ask_form"):
        question = st.text_area(
            "Question",
            placeholder="Ask a question about the indexed documents…",
            height=120,
        )
        submitted = st.form_submit_button("Ask ACWM", type="primary")

    show_result = True
    if submitted:
        cleaned = str(question or "").strip()
        if not cleaned:
            st.warning("Enter a question first.")
            show_result = False
        else:
            with st.spinner("Running the ACWM pipeline…"):
                result = client.query(
                    cleaned,
                    method=method,
                    skip_generation=bool(skip_generation),
                )
            if result.ok:
                if isinstance(result.data, Mapping):
                    st.session_state[LAST_QUERY_KEY] = result.data
                else:
                    st.error("The backend returned an unexpected response payload.")
                    show_result = False
            else:
                show_result = False
                if result.status_code == 400:
                    st.warning(result.error_text())
                    st.info(
                        "Upload at least one document on the Documents page, then "
                        "ask the question again."
                    )
                else:
                    render_error(result)

    if show_result:
        stored = st.session_state.get(LAST_QUERY_KEY)
        if isinstance(stored, Mapping):
            st.divider()
            render_query_result(stored)
        else:
            st.info("No query has been run yet. Ask a question to see the answer here.")


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
