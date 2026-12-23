"""Ask page: run a query through the ACWM pipeline and show the answer."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from contextlib import contextmanager
from html import escape as _escape_html
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import ACWMClient, get_client, result_method  # noqa: E402
from app.frontend.components.charts import (  # noqa: E402
    ACWM_STAGES,
    METHOD_LABELS,
    stage_latency_figure,
)
from app.frontend.components.layout import (  # noqa: E402
    METHOD_DESCRIPTIONS,
    method_display_label,
    method_spec,
    method_stage_flags,
    render_error,
    render_method_notice,
    render_mock_badge,
    render_page_header,
    render_page_link,
)
from app.frontend.components.status import render_offline_banner  # noqa: E402
from app.frontend.components.trace import (  # noqa: E402
    LAST_QUERY_KEY,
    query_latency_ms,
    record_trace_in_session,
)

#: Methods the Phase-6 backend executes live (ACWM plus the four baselines).
METHOD_OPTIONS: Tuple[str, ...] = (
    "acwm",
    "fixed_topk",
    "full_context",
    "reranked",
    "fixed_compression",
)

#: Session-state keys shared by the pill composer, uploader and probe queries.
QUESTION_KEY = "acwm_ask_question"
_SUBMIT_KEY = "acwm_ask_pending_submit"
_TOOLS_OPEN_KEY = "acwm_ask_tools_open"
_UPLOADER_VER_KEY = "acwm_ask_uploader_ver"
_LAST_UPLOAD_SIG_KEY = "acwm_ask_last_upload_sig"
_UPLOAD_FEEDBACK_KEY = "acwm_ask_upload_feedback"

_ALLOWED_EXTENSIONS: List[str] = ["pdf", "docx", "txt", "md"]
_MIME_TYPES: Dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
}

#: Optional starter questions (generic prompts, not benchmark answers).
PROBE_QUERIES: Tuple[Tuple[str, str], ...] = (
    ("Dataset", "What dataset was used for the evaluation?"),
    ("Summarize", "Summarize the main contributions of the indexed documents."),
    ("Compare", "Compare the methods or approaches described in the documents."),
)

#: Compact labels for the 8-stage pipeline ribbon, in order.
_RIBBON_STAGES: Tuple[str, ...] = (
    "Query analysis",
    "Adaptive budget",
    "Retrieval",
    "Hybrid ranking",
    "MMR selection",
    "Budget check",
    "Compression",
    "Assembly & answer",
)

_INLINE_LOADER_TEMPLATE = """<style>
.acwm-inline-loader {
display: inline-flex;
align-items: center;
gap: 0.7rem;
margin: 0.4rem 0 0.65rem;
padding: 0.6rem 0.9rem;
background: linear-gradient(160deg, rgba(22, 23, 27, 0.96), rgba(12, 13, 16, 0.96));
border: 1px solid #26282F;
border-left: 3px solid #22D3EE;
border-radius: 12px;
color: #E8E9EE;
font-family: "Cascadia Code", Consolas, monospace;
font-size: 0.8rem;
box-shadow: 0 0 18px rgba(34, 211, 238, 0.12);
}
.acwm-inline-ring {
width: 18px;
height: 18px;
border-radius: 999px;
border: 2.5px solid #26282F;
border-top-color: #22D3EE;
border-bottom-color: #FACC15;
animation: acwm-inline-spin 0.9s linear infinite;
flex-shrink: 0;
}
@keyframes acwm-inline-spin {
to { transform: rotate(360deg); }
}
@media (prefers-reduced-motion: reduce) {
.acwm-inline-ring {
animation: none;
}
}
</style>
<div class="acwm-inline-loader" role="status" aria-live="polite">
<span class="acwm-inline-ring"></span>
<span>__LABEL__</span>
</div>"""

_BULLET_RE = re.compile(r"^\s*(?:[-*•])\s+(.*)$")
_NUMBERED_RE = re.compile(r"^\s*\d+[.)]\s+(.*)$")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.*)$")
_CODE_RE = re.compile(r"`([^`]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")


@contextmanager
def _loading_cycle(label: str) -> Iterator[None]:
    """Display an inline themed ACWM spinner while a query or upload runs."""
    slot = st.empty()
    slot.markdown(
        _INLINE_LOADER_TEMPLATE.replace("__LABEL__", _escape_html(label)),
        unsafe_allow_html=True,
    )
    try:
        yield
    finally:
        slot.empty()


def _text(value: Any, fallback: str = "?") -> str:
    """Return *value* as display text."""
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


def _as_mapping(value: Any) -> Mapping[str, Any]:
    """Return *value* as a mapping, or an empty mapping."""
    return value if isinstance(value, Mapping) else {}


def _number(value: Any) -> Optional[float]:
    """Return *value* as a float, or ``None`` when it is not numeric."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _method_key(method: Any) -> str:
    """Return a normalized method key (``"acwm"`` when blank)."""
    return str(method or "").strip().lower() or "acwm"


def _method_label(method: Any) -> str:
    """Return a compact display label for *method* (never empty)."""
    key = _method_key(method)
    return METHOD_LABELS.get(key) or method_display_label(key)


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


# ── Inline document upload from the '+' popover ─────────────────────
def _resolve_backend_url(client: ACWMClient) -> str:
    """Return the FastAPI backend base URL with no trailing slash."""
    for attr in ("base_url", "_base_url"):
        raw = getattr(client, attr, None)
        if raw:
            text = str(raw).strip().rstrip("/")
            if text:
                return text
    return os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").strip().rstrip("/")


def _guess_mime(filename: str, fallback: Any) -> str:
    """Return an explicit MIME type for supported document extensions."""
    ext = Path(filename).suffix.lower()
    if ext in _MIME_TYPES:
        return _MIME_TYPES[ext]
    text = str(fallback or "").strip()
    return text or "application/octet-stream"


def _summarize_upload_response(
    payload: Any, fallback_names: Sequence[str]
) -> Tuple[str, str]:
    """Return ``(level, message)`` summarizing a ``POST /documents/upload`` reply."""
    items: List[Mapping[str, Any]] = []
    if isinstance(payload, list):
        items = [row for row in payload if isinstance(row, Mapping)]
    elif isinstance(payload, Mapping):
        nested: Optional[List[Any]] = None
        for key in ("results", "documents", "uploaded", "files"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                nested = candidate
                break
        if nested is not None:
            items = [row for row in nested if isinstance(row, Mapping)]
        elif any(k in payload for k in ("filename", "doc_id", "status")):
            items = [payload]

    if not items:
        names = ", ".join(fallback_names)
        return "success", "Indexed: {names}".format(names=names)

    ok_parts: List[str] = []
    fail_parts: List[str] = []
    for row in items:
        fname = _text(row.get("filename"), "document")
        status = _text(row.get("status"), "uploaded")
        status_lower = status.lower()
        meta: List[str] = [status]
        chunk_val = row.get("chunks_created")
        if chunk_val is None:
            chunk_val = row.get("num_chunks")
        if chunk_val is not None:
            meta.append("{0} chunks".format(_text(chunk_val)))
        detail = "{fname} ({meta})".format(fname=fname, meta=", ".join(meta))
        if any(word in status_lower for word in ("error", "fail", "reject")):
            err = row.get("error") or row.get("message")
            if err:
                detail = "{detail}: {err}".format(detail=detail, err=_text(err))
            fail_parts.append(detail)
        else:
            ok_parts.append(detail)

    if ok_parts and not fail_parts:
        return "success", "Indexed: " + " · ".join(ok_parts)
    if ok_parts and fail_parts:
        msg = "Indexed: {ok} | Failed: {bad}".format(
            ok=" · ".join(ok_parts),
            bad=" · ".join(fail_parts),
        )
        return "warning", msg
    return "error", "Upload failed: " + " · ".join(fail_parts)


def _upload_documents_http(
    client: ACWMClient,
    file_payloads: Sequence[Tuple[str, bytes, str]],
) -> Tuple[str, str]:
    """Upload documents to ``POST /documents/upload`` under field ``files``."""
    import httpx

    url = _resolve_backend_url(client) + "/documents/upload"
    multipart = [
        ("files", (name, data, mime))
        for name, data, mime in file_payloads
    ]
    fallback_names = [name for name, _, _ in file_payloads]
    try:
        response = httpx.post(url, files=multipart, timeout=180.0)
    except Exception as exc:  # noqa: BLE001 - network errors must show in UI
        return "error", "Could not reach backend for upload: {err}".format(err=exc)

    if response.status_code >= 400:
        detail = ""
        try:
            err_body = response.json()
            if isinstance(err_body, Mapping):
                detail = str(err_body.get("detail") or err_body.get("error") or "")
        except Exception:  # noqa: BLE001
            detail = ""
        if not detail:
            detail = str(response.text or "").strip()[:300]
        return (
            "error",
            "Upload failed (HTTP {code}): {detail}".format(
                code=response.status_code,
                detail=detail or "request rejected",
            ),
        )

    try:
        data = response.json()
    except Exception:  # noqa: BLE001
        data = None
    return _summarize_upload_response(data, fallback_names)


def _handle_pill_uploads(client: ACWMClient, uploaded_files: Sequence[Any]) -> None:
    """Upload newly selected files once, then reset the uploader and refresh."""
    if not uploaded_files:
        st.session_state[_LAST_UPLOAD_SIG_KEY] = None
        return

    file_payloads: List[Tuple[str, bytes, str]] = []
    sig_parts: List[Tuple[str, int, str]] = []
    for item in uploaded_files:
        name = _text(getattr(item, "name", None), "document")
        getter = getattr(item, "getvalue", None)
        if not callable(getter):
            continue
        raw = getter()
        if not isinstance(raw, (bytes, bytearray)):
            continue
        data = bytes(raw)
        digest = hashlib.sha256(data).hexdigest()[:16]
        mime = _guess_mime(name, getattr(item, "type", None))
        file_payloads.append((name, data, mime))
        sig_parts.append((name, len(data), digest))

    if not file_payloads:
        return

    signature = tuple(sig_parts)
    if signature == st.session_state.get(_LAST_UPLOAD_SIG_KEY):
        return

    st.session_state[_LAST_UPLOAD_SIG_KEY] = signature
    label_names = ", ".join(name for name, _, _ in file_payloads)
    if len(label_names) > 48:
        label_names = "{count} documents".format(count=len(file_payloads))

    with _loading_cycle("Uploading & indexing {names}…".format(names=label_names)):
        level, message = _upload_documents_http(client, file_payloads)

    st.session_state[_UPLOAD_FEEDBACK_KEY] = (level, message)
    if level in ("success", "warning"):
        current_ver = int(st.session_state.get(_UPLOADER_VER_KEY, 0))
        st.session_state[_UPLOADER_VER_KEY] = current_ver + 1
        st.session_state[_LAST_UPLOAD_SIG_KEY] = None
        st.rerun()


def _render_upload_feedback() -> None:
    """Display the latest upload result right below the Ask pill bar."""
    feedback = st.session_state.get(_UPLOAD_FEEDBACK_KEY)
    if not isinstance(feedback, (list, tuple)) or len(feedback) != 2:
        return
    level, message = feedback
    if level == "success":
        st.success(str(message))
    elif level == "warning":
        st.warning(str(message))
    else:
        st.error(str(message))


# ── Safe mini Markdown for the answer card ──────────────────────────
def _inline_html(escaped: str) -> str:
    """Apply a tiny, safe inline Markdown subset to already-escaped text."""
    codes: List[str] = []

    def keep_code(match: "re.Match[str]") -> str:
        codes.append("<code>" + match.group(1) + "</code>")
        return "\x00{0}\x00".format(len(codes) - 1)

    text = _CODE_RE.sub(keep_code, escaped)
    text = _LINK_RE.sub(
        lambda m: (
            '<a href="{url}" target="_blank" rel="noopener noreferrer">'
            "{label}</a>"
        ).format(url=m.group(2), label=m.group(1)),
        text,
    )
    text = _BOLD_RE.sub(lambda m: "<strong>" + m.group(1) + "</strong>", text)
    text = _ITALIC_RE.sub(lambda m: "<em>" + m.group(1) + "</em>", text)
    for index, code in enumerate(codes):
        text = text.replace("\x00{0}\x00".format(index), code)
    return text


def _mini_markdown(text: Any) -> str:
    """Render paragraphs, lists, headings and basic inline styling safely.

    Everything is HTML-escaped first, so text from the backend or the LLM can
    never inject markup.  Unknown Markdown syntax simply stays as plain text.
    """
    raw = "" if text is None else str(text)
    parts: List[str] = []
    paragraph: List[str] = []
    list_kind: Optional[str] = None

    def flush_paragraph() -> None:
        if paragraph:
            parts.append("<p>" + "<br>".join(paragraph) + "</p>")
            paragraph.clear()

    def close_list() -> None:
        nonlocal list_kind
        if list_kind:
            parts.append("</{0}>".format(list_kind))
            list_kind = None

    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            close_list()
            continue

        heading = _HEADING_RE.match(line)
        if heading:
            flush_paragraph()
            close_list()
            parts.append(
                '<div class="acwm-answer-h">'
                + _inline_html(_escape_html(heading.group(1).strip()))
                + "</div>"
            )
            continue

        bullet = _BULLET_RE.match(line)
        numbered = _NUMBERED_RE.match(line)
        kind = "ul" if bullet else ("ol" if numbered else None)
        if kind is not None:
            flush_paragraph()
            if list_kind != kind:
                close_list()
                list_kind = kind
                parts.append("<{0}>".format(kind))
            matched = bullet if bullet is not None else numbered
            content = matched.group(1) if matched is not None else ""
            parts.append("<li>" + _inline_html(_escape_html(content)) + "</li>")
            continue

        close_list()
        paragraph.append(_inline_html(_escape_html(stripped)))

    flush_paragraph()
    close_list()
    rendered = "".join(parts)
    return rendered if rendered.strip() else "<p></p>"


# ── HTML fragments ─────────────────────────────────────────────────
def _chip(label: str, variant: str = "") -> str:
    """Return a styled chip span; *label* is escaped."""
    classes = "acwm-chip" + (" acwm-chip-" + variant if variant else "")
    return '<span class="{cls}">{label}</span>'.format(
        cls=classes, label=_escape_html(str(label))
    )


def _chips_row(chips: Sequence[str]) -> str:
    """Wrap pre-rendered chip spans in a flex row."""
    return '<div class="acwm-chip-row">' + "".join(chips) + "</div>"


def _answer_card_html(
    answer: Any, payload: Mapping[str, Any], flags: Mapping[str, bool]
) -> str:
    """Build the answer hero card with method and query chips."""
    method = result_method(payload)
    analysis = _as_mapping(payload.get("query_analysis"))
    chips: List[str] = [_chip(_method_label(method), "method")]
    if analysis.get("query_type"):
        query_type_text = _text(analysis.get("query_type"))
        chips.append(_chip("Query type: {value}".format(value=query_type_text)))
    if flags.get("query_analysis_display_only"):
        chips.append(_chip("query analysis: diagnostic only", "dim"))
    context_tokens = payload.get("context_tokens")
    if context_tokens is not None:
        chips.append(_chip("{value} tokens".format(value=_text(context_tokens))))

    return (
        '<div class="acwm-answer-card">'
        '<div class="acwm-answer-top">' + "".join(chips) + "</div>"
        '<div class="acwm-answer-body">' + _mini_markdown(answer) + "</div></div>"
    )


def _usage_html(
    budget: Mapping[str, Any],
    context_tokens: Any,
    budget_reported: bool,
) -> Optional[str]:
    """Return a budget-usage progress bar derived from measured values only."""
    if not budget_reported:
        return None
    budget_tokens = _number(budget.get("budget_tokens"))
    actual = _number(context_tokens)
    if budget_tokens is None or actual is None or budget_tokens <= 0:
        return None
    percentage = max(0.0, min(100.0, (actual / budget_tokens) * 100.0))
    over = actual > budget_tokens
    fill_class = "acwm-usage-fill acwm-usage-over" if over else "acwm-usage-fill"
    note = "context exceeds B(q)" if over else "within B(q)"
    return (
        '<div class="acwm-usage">'
        '<div class="acwm-usage-head">'
        "<span>Context usage vs adaptive budget</span>"
        "<span><strong>{actual:g} / {budget:g}</strong> tokens · "
        "{pct:.0f}% ({note})</span>"
        "</div>"
        '<div class="acwm-usage-track">'
        '<div class="{cls}" style="width: {pct:.1f}%"></div>'
        "</div>"
        "</div>"
    ).format(
        actual=actual,
        budget=budget_tokens,
        pct=percentage,
        cls=fill_class,
        note=note,
    )


def _stage_states(
    flags: Mapping[str, bool],
    compression: Mapping[str, Any],
) -> List[str]:
    """Return the ribbon state of each ACWM stage for the executed method."""
    adaptive = bool(flags.get("uses_adaptive_budget"))
    compression_used = bool(flags.get("uses_compression"))
    compression_ran = compression_used and bool(compression.get("was_compressed"))
    return [
        "standby" if flags.get("query_analysis_display_only") else "active",
        "active" if adaptive else "off",
        "active",
        "active" if flags.get("uses_hybrid_ranking") else "off",
        "active" if flags.get("uses_mmr") else "off",
        "active" if adaptive else "off",
        "active" if compression_ran else ("standby" if compression_used else "off"),
        "active",
    ]


def render_stage_ribbon(
    flags: Mapping[str, bool],
    compression: Mapping[str, Any],
) -> None:
    """Render the 8-stage pipeline ribbon for the executed method."""
    states = _stage_states(flags, compression)
    steps: List[str] = []
    for index, (label, state) in enumerate(zip(_RIBBON_STAGES, states), 1):
        steps.append(
            '<div class="acwm-ribbon-step acwm-step-{state}">'
            '<span class="acwm-ribbon-num">{index}</span>'
            '<span class="acwm-ribbon-label">{label}</span>'
            "</div>".format(
                state=state,
                index=index,
                label=_escape_html(label),
            )
        )
    legend = (
        '<div class="acwm-ribbon-legend">'
        '<span><span class="acwm-legend-dot acwm-legend-active"></span>ran for this query</span>'
        '<span><span class="acwm-legend-dot acwm-legend-standby"></span>available, not triggered / diagnostic</span>'
        '<span><span class="acwm-legend-dot acwm-legend-off"></span>not used by this method</span>'
        "</div>"
    )
    st.markdown(
        '<div class="acwm-ribbon">' + "".join(steps) + "</div>" + legend,
        unsafe_allow_html=True,
    )


def _analysis_chips(
    analysis: Mapping[str, Any],
    display_only: bool,
) -> List[str]:
    """Return chips for the query-analysis fields the backend reported."""
    chips: List[str] = []
    specs: Tuple[Tuple[str, str], ...] = (
        ("Complexity", "complexity_score"),
        ("Confidence", "confidence"),
        ("Estimated passages", "estimated_passages"),
    )
    for label, key in specs:
        value = analysis.get(key)
        if value is not None:
            chips.append(_chip("{label}: {value}".format(label=label, value=_text(value))))
    if analysis.get("evidence_requirement"):
        evidence_text = _text(analysis.get("evidence_requirement"))
        variant = "dim" if display_only else ""
        chips.append(_chip("Evidence: {value}".format(value=evidence_text), variant))
    return chips


def _compression_chips(
    compression: Mapping[str, Any], flags: Mapping[str, bool]
) -> List[str]:
    """Return chips describing the compression stage outcome, if the method uses it."""
    if not flags.get("uses_compression"):
        return []
    if not compression.get("was_compressed"):
        return [_chip("Context fit within B(q) — compression not triggered")]

    chips: List[str] = [_chip("Context compressed", "warn")]
    original = compression.get("original_tokens")
    compressed = compression.get("compressed_tokens")
    if original is not None and compressed is not None:
        token_label = "{orig} → {comp} tokens".format(
            orig=_text(original),
            comp=_text(compressed),
        )
        chips.append(_chip(token_label))
    ratio = _number(compression.get("compression_ratio"))
    if ratio is not None:
        chips.append(_chip("ratio {value:.3f}".format(value=ratio)))
    elif compression.get("compression_ratio") is not None:
        ratio_text = _text(compression.get("compression_ratio"))
        chips.append(_chip("ratio {value}".format(value=ratio_text)))
    if compression.get("retained_sentences") is not None:
        retained_text = _text(compression.get("retained_sentences"))
        chips.append(_chip("retained {value} sentences".format(value=retained_text)))
    if compression.get("removed_count") is not None:
        removed_text = _text(compression.get("removed_count"))
        chips.append(_chip("removed {value} sentences".format(value=removed_text)))
    return chips


# ── Sources ────────────────────────────────────────────────────────
def _source_card_html(index: int, source: Any) -> str:
    """Render one source entry as an expandable citation card."""
    number = '<span class="acwm-source-num">{index}</span>'.format(index=index)
    if not isinstance(source, Mapping):
        return (
            '<div class="acwm-source-card">'
            '<div class="acwm-source-raw">'
            + number
            + " "
            + _escape_html(str(source))
            + "</div></div>"
        )

    label = (
        source.get("doc_filename")
        or source.get("filename")
        or source.get("source")
        or source.get("title")
        or "Source {index}".format(index=index)
    )
    meta: List[str] = []
    if source.get("page_num") is not None:
        page_text = _escape_html(str(source.get("page_num")))
        meta.append('<span class="acwm-source-chip">Page {page}</span>'.format(page=page_text))
    if source.get("chunk_id"):
        chunk_text = _escape_html(str(source.get("chunk_id")))
        meta.append('<span class="acwm-source-chip">Chunk {chunk}</span>'.format(chunk=chunk_text))

    snippet = source.get("text") or source.get("snippet") or source.get("content")
    if snippet:
        body = '<div class="acwm-source-text">' + _mini_markdown(snippet) + "</div>"
    else:
        body = ""

    meta_row = '<div class="acwm-source-meta">' + "".join(meta) + "</div>" if meta else ""
    return (
        '<details class="acwm-source-card">'
        "<summary>"
        + number
        + '<span class="acwm-source-name">'
        + _escape_html(str(label))
        + "</span>"
        "</summary>"
        + meta_row
        + body
        + "</details>"
    )


def _count_label(count: int, noun: str) -> str:
    """Return ``"1 source"`` / ``"3 sources"``."""
    return "{0} {1}".format(count, noun if count == 1 else noun + "s")


def render_sources(sources: Any) -> None:
    """Render answer sources defensively as expandable citation cards."""
    st.subheader("Sources")
    if not isinstance(sources, (list, tuple)) or not sources:
        st.caption("The backend returned no source references for this answer.")
        return

    st.caption(
        "{count} cited in the answer. Select a card to read its excerpt.".format(
            count=_count_label(len(sources), "source")
        )
    )
    cards = [
        _source_card_html(index, source)
        for index, source in enumerate(sources, 1)
    ]
    st.markdown(
        '<div class="acwm-source-list">' + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )


def _ordered_passages(
    passages: Any,
    passage_ids: Any,
) -> List[Mapping[str, Any]]:
    """Return assembled passages in ``assembled_passage_ids`` order when given."""
    rows = (
        [row for row in passages if isinstance(row, Mapping)]
        if isinstance(passages, (list, tuple))
        else []
    )
    if not isinstance(passage_ids, (list, tuple)) or not passage_ids:
        return rows
    by_id: Dict[str, Mapping[str, Any]] = {}
    for row in rows:
        chunk_id = row.get("chunk_id")
        if chunk_id is not None and str(chunk_id) not in by_id:
            by_id[str(chunk_id)] = row
    ordered: List[Mapping[str, Any]] = []
    for raw_id in passage_ids:
        row = by_id.get(str(raw_id))
        if row is not None and row not in ordered:
            ordered.append(row)
    return ordered or rows


def render_evidence_passages(payload: Mapping[str, Any]) -> None:
    """Show the assembled context passages when the backend cited no sources."""
    sources = payload.get("sources")
    if isinstance(sources, (list, tuple)) and sources:
        return
    rows = _ordered_passages(
        payload.get("assembled_passages"), payload.get("assembled_passage_ids")
    )
    if not rows:
        return
    st.subheader("Evidence passages")
    st.caption(
        "The backend returned no explicit source citations; these {count} are "
        "the final assembled context in Stage-8 document order.".format(
            count=_count_label(len(rows), "passage")
        )
    )
    cards = [_source_card_html(index, row) for index, row in enumerate(rows, 1)]
    st.markdown(
        '<div class="acwm-source-list">' + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )


# ── Method provenance ──────────────────────────────────────────────
def _unused_stages(flags: Mapping[str, bool]) -> List[str]:
    """Return the ACWM stages this method does not use, for an honest caption."""
    unused: List[str] = []
    if not flags.get("uses_adaptive_budget"):
        unused.append("adaptive context budget (Stage 2)")
    if not flags.get("uses_hybrid_ranking"):
        unused.append("hybrid relevance ranking (Stage 4)")
    if not flags.get("uses_mmr"):
        unused.append("MMR diversity selection (Stage 5)")
    if not flags.get("uses_compression"):
        unused.append("conditional extractive compression (Stage 7)")
    return unused


def render_method_provenance(payload: Mapping[str, Any]) -> Dict[str, bool]:
    """Render which method executed and which ACWM stages it skipped."""
    method = result_method(payload)
    metadata = _as_mapping(payload.get("metadata"))
    flags = method_stage_flags(metadata, method)
    label = _method_label(method)

    st.caption("Executed method: **{label}**".format(label=label))

    parts: List[str] = []
    if method and method != "acwm":
        unused = _unused_stages(flags)
        if unused:
            parts.append(
                "Runs live on the same corpus but does not use: {stages}.".format(
                    stages=", ".join(unused)
                )
            )
    if flags.get("query_analysis_display_only"):
        parts.append(
            "Query analysis is display-only for this method and did not select "
            "its context."
        )
    if parts:
        st.caption(" ".join(parts))
    return flags


# ── Execution trace bar ────────────────────────────────────────────
def _trace_bar_html(payload: Mapping[str, Any], flags: Mapping[str, bool]) -> str:
    """Return the compact measured execution-trace strip for one result."""
    analysis = _as_mapping(payload.get("query_analysis"))
    budget = _as_mapping(payload.get("budget_estimate"))
    compression = _as_mapping(payload.get("compression"))

    intent = _text(analysis.get("query_type"), "—")

    if flags.get("uses_adaptive_budget"):
        budget_number = _number(budget.get("budget_tokens"))
        if budget_number is None:
            allocated = "—"
        else:
            allocated = "{0} tok".format(int(round(budget_number)))
    else:
        allocated = "n/a"

    context_text = _text(payload.get("context_tokens"), "—")
    used_tokens = "—" if context_text == "—" else "{0} tok".format(context_text)

    if flags.get("uses_compression"):
        triggered = "Yes" if compression.get("was_compressed") else "No"
    else:
        triggered = "n/a"

    latency = query_latency_ms(payload)
    total_latency = "—" if latency is None else "{0:.1f} ms".format(latency)

    items: List[Tuple[str, str]] = [
        ("Intent", intent),
        ("Allocated B(q)", allocated),
        ("Used Tokens", used_tokens),
        ("Compression Triggered", triggered),
        ("Total Latency", total_latency),
    ]

    pills = "".join(
        '<span class="acwm-trace-item">'
        '<span class="acwm-trace-key">{key}</span>'
        '<span class="acwm-trace-val">{value}</span>'
        "</span>".format(key=_escape_html(key), value=_escape_html(value))
        for key, value in items
    )
    return '<div class="acwm-trace-bar">{pills}</div>'.format(pills=pills)


def _render_trace_json(payload: Mapping[str, Any]) -> None:
    """Offer the raw query trace as copyable JSON inside an expander."""
    with st.expander("Copy Trace JSON", expanded=False):
        st.code(
            json.dumps(payload, indent=2, sort_keys=True, default=str),
            language="json",
        )


# ── Result rendering ───────────────────────────────────────────────
def render_query_result(payload: Mapping[str, Any]) -> None:
    """Render a ``/query`` response payload."""
    analysis = _as_mapping(payload.get("query_analysis"))
    budget = _as_mapping(payload.get("budget_estimate"))
    compression = _as_mapping(payload.get("compression"))
    metadata = _as_mapping(payload.get("metadata"))

    render_mock_badge(bool(payload.get("is_mock")))
    flags = render_method_provenance(payload)

    st.markdown(_trace_bar_html(payload, flags), unsafe_allow_html=True)

    st.subheader("Answer")
    answer = payload.get("answer")
    if answer is None or not str(answer).strip():
        st.info(
            "No answer was generated. Generation may have been skipped, or the "
            "configured provider reported itself unavailable."
        )
    else:
        st.markdown(
            _answer_card_html(answer, payload, flags), unsafe_allow_html=True
        )

    budget_reported = metadata.get("budget_estimate_available") is not False
    budget_value = (
        _text(budget.get("budget_tokens"), "—") if budget_reported else "—"
    )
    metrics: List[Tuple[str, str]] = [
        (
            "Query type"
            if not flags.get("query_analysis_display_only")
            else "Query type (diagnostic)",
            _text(analysis.get("query_type")),
        )
    ]
    if flags.get("uses_adaptive_budget"):
        metrics.append(("Budget (tokens)", budget_value))
    else:
        metrics.append(("Budget (diagnostic only)", budget_value))
    metrics.append(("Context tokens", _text(payload.get("context_tokens"), "—")))
    if flags.get("uses_compression"):
        metrics.append(
            (
                "Compression",
                "Applied" if compression.get("was_compressed") else "Skipped",
            )
        )

    columns = st.columns(len(metrics))
    for column, (label, value) in zip(columns, metrics):
        column.metric(label, value)

    usage = _usage_html(
        budget,
        payload.get("context_tokens"),
        budget_reported and bool(flags.get("uses_adaptive_budget")),
    )
    if usage:
        st.markdown(usage, unsafe_allow_html=True)

    if not flags.get("uses_adaptive_budget"):
        st.caption("Budget B(q) is diagnostic only (not used by this method).")
    elif budget.get("reason"):
        st.caption(
            "Budget rationale: {reason}".format(reason=str(budget.get("reason")))
        )

    if not flags.get("uses_compression"):
        st.caption("This method does not use conditional extractive compression.")

    st.caption(
        "Executed pipeline — solid = ran, dashed amber = available but not "
        "triggered (or diagnostic), faded = not used by this method."
    )
    render_stage_ribbon(flags, compression)

    detail_chips = _analysis_chips(
        analysis, bool(flags.get("query_analysis_display_only"))
    )
    detail_chips.extend(_compression_chips(compression, flags))
    if detail_chips:
        st.markdown(_chips_row(detail_chips), unsafe_allow_html=True)

    st.subheader("Stage latencies")
    timing = payload.get("timing")
    has_stage_timing = isinstance(timing, Mapping) and any(
        key in timing for key in ACWM_STAGES
    )
    if has_stage_timing:
        st.plotly_chart(
            stage_latency_figure(timing),
            use_container_width=True,
        )
    else:
        st.caption(
            "Per-stage timings are reported for ACWM only; this method reports a "
            "single total latency."
        )
        total_ms = query_latency_ms(payload)
        if total_ms is None:
            st.caption("The backend did not report a latency for this method.")
        else:
            st.metric(
                "Total method latency (ms)", "{value:.1f}".format(value=total_ms)
            )

    st.divider()
    render_sources(payload.get("sources"))
    render_evidence_passages(payload)
    _render_trace_json(payload)
    render_page_link("pages/inspection.py", "Inspect Pipeline Trace →")


# ── Composer ───────────────────────────────────────────────────────
def render_method_hint(
    method: str,
    settings: Optional[Mapping[str, Any]] = None,
    health: Optional[Mapping[str, Any]] = None,
) -> None:
    """Render the selected method's description and live specification."""
    key = _method_key(method)
    description = METHOD_DESCRIPTIONS.get(key)
    if description is None:
        return
    title = method_display_label(key)
    spec = method_spec(key, settings=settings, health=health)
    spec_html = (
        '<div class="acwm-method-spec">{spec}</div>'.format(spec=_escape_html(spec))
        if spec
        else ""
    )
    st.markdown(
        '<div class="acwm-method-hint">'
        "<div>"
        '<div class="acwm-method-hint-title">{title}</div>'
        '<div class="acwm-method-hint-desc">{description}</div>'
        "{spec}"
        "</div></div>".format(
            title=_escape_html(title),
            description=_escape_html(description),
            spec=spec_html,
        ),
        unsafe_allow_html=True,
    )


def _queue_submit() -> None:
    """Queue a query run when the user presses Enter in the pill input."""
    if str(st.session_state.get(QUESTION_KEY, "")).strip():
        st.session_state[_SUBMIT_KEY] = True


def _set_probe_question(prompt: str) -> None:
    """Fill the pill question box with a starter query without running it."""
    st.session_state[QUESTION_KEY] = prompt
    st.session_state[_TOOLS_OPEN_KEY] = False


def _render_plus_menu(uploader_ver: int) -> List[Any]:
    """Render document upload, starter queries and Documents link inside ``+``."""
    st.markdown("**Upload documents**")
    st.caption("PDF, DOCX, TXT, or MD — files index into the corpus automatically.")
    uploaded = st.file_uploader(
        "Upload documents",
        type=_ALLOWED_EXTENSIONS,
        accept_multiple_files=True,
        key="acwm_pill_uploader_{ver}".format(ver=uploader_ver),
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Or fill a starter question (press ↑ or Enter to run).")
    for index, (label, prompt) in enumerate(PROBE_QUERIES):
        st.button(
            "{label}: {prompt}".format(label=label, prompt=prompt),
            key="acwm_probe_query_{index}".format(index=index),
            help=prompt,
            use_container_width=True,
            on_click=_set_probe_question,
            args=(prompt,),
        )
    st.divider()
    render_page_link("pages/documents.py", "Manage / Delete Documents →")
    return list(uploaded) if uploaded else []


def _render_question_pill() -> Tuple[str, bool, List[Any]]:
    """Render the ``+  [question]  ↑`` pill bar.

    Returns ``(question_text, submitted, uploaded_files)``.
    """
    uploader_ver = int(st.session_state.get(_UPLOADER_VER_KEY, 0))
    uploaded_files: List[Any] = []

    with st.container():
        st.markdown('<div class="acwm-pill-mark"></div>', unsafe_allow_html=True)
        col_plus, col_input, col_send = st.columns([1, 14, 1])

        with col_plus:
            if hasattr(st, "popover"):
                with st.popover("+"):
                    uploaded_files = _render_plus_menu(uploader_ver)
            else:
                if st.button(
                    "+",
                    key="acwm_pill_plus_btn",
                    help="Upload documents or pick a probe query",
                ):
                    st.session_state[_TOOLS_OPEN_KEY] = not st.session_state.get(
                        _TOOLS_OPEN_KEY, False
                    )

        with col_input:
            st.text_input(
                "Question",
                key=QUESTION_KEY,
                placeholder="Ask a question about the indexed documents…",
                label_visibility="collapsed",
                on_change=_queue_submit,
            )

        with col_send:
            send_clicked = st.button(
                "↑",
                key="acwm_pill_send_btn",
                help="Run query",
            )

    if not hasattr(st, "popover") and st.session_state.get(_TOOLS_OPEN_KEY, False):
        with st.expander("Upload documents & starter queries", expanded=True):
            uploaded_files = _render_plus_menu(uploader_ver)

    question = str(st.session_state.get(QUESTION_KEY, ""))
    pending = bool(st.session_state.pop(_SUBMIT_KEY, False))
    return question, bool(send_clicked or pending), uploaded_files


def _render_readiness_strip(health: Mapping[str, Any]) -> None:
    """Show corpus readiness (indexed documents / chunks) before asking."""
    documents = health.get("documents_indexed")
    chunks = health.get("total_chunks")
    try:
        document_count = int(documents) if documents is not None else 0
    except (TypeError, ValueError):
        document_count = 0
    try:
        chunk_count = int(chunks) if chunks is not None else 0
    except (TypeError, ValueError):
        chunk_count = 0

    ready = document_count > 0
    if not ready:
        docs_text = "0 docs"
        chunks_text = "0 chunks"
    else:
        docs_text = "{0} {1}".format(
            document_count, "doc" if document_count == 1 else "docs"
        )
        chunks_text = "{0} {1}".format(
            chunk_count, "chunk" if chunk_count == 1 else "chunks"
        )
    state_text = "Ready" if ready else "Empty"
    text = "Active Corpus: {docs} · {chunks} · {state}".format(
        docs=docs_text, chunks=chunks_text, state=state_text
    )
    st.markdown(
        '<div class="acwm-readiness-strip">{text}</div>'.format(
            text=_escape_html(text)
        ),
        unsafe_allow_html=True,
    )
    if not ready:
        st.caption(
            "Click + in the question bar to upload a document and activate the corpus."
        )


def _settings_positive_int(
    settings: Optional[Mapping[str, Any]],
    keys: Tuple[str, ...],
    default: int,
) -> int:
    """Return the first positive reported setting among *keys*, else *default*."""
    data = _as_mapping(settings)
    for key in keys:
        number = _number(data.get(key))
        if number is not None and number > 0:
            return int(round(number))
    return default


def render(client: ACWMClient) -> None:
    """Render the ask page."""
    render_page_header(
        "Ask questions",
        "Ask a question, watch the pipeline budget and compress its evidence, "
        "then inspect the grounded answer and citations.",
    )

    health_data: Mapping[str, Any] = {}
    health_result = client.health()
    if not health_result.ok:
        render_offline_banner(health_result)
    else:
        health_data = (
            health_result.data if isinstance(health_result.data, Mapping) else {}
        )
        _render_readiness_strip(health_data)

    settings_data = _load_settings(client)

    # 1. Question pill bar (above Method selection) with '+' document upload
    question, submitted, uploaded_files = _render_question_pill()
    _handle_pill_uploads(client, uploaded_files)
    if submitted:
        st.session_state.pop(_UPLOAD_FEEDBACK_KEY, None)
    _render_upload_feedback()

    # 2. Method selection & live spec hint
    method = st.selectbox(
        "Method",
        list(METHOD_OPTIONS),
        index=0,
        format_func=method_display_label,
        help=(
            "All five methods execute live. Baseline methods do not use ACWM's "
            "adaptive budget, MMR selection or compression."
        ),
    )
    method_key = _method_key(method)
    render_method_notice(method_key)
    render_method_hint(method_key, settings=settings_data, health=health_data)

    # 3. Advanced options
    skip_generation = False
    override_budget = False
    budget_override: Optional[float] = None
    override_pool = False
    candidate_pool_size: Optional[float] = None

    budget_default = _settings_positive_int(
        settings_data, ("budget_min_tokens", "budget_min"), 256
    )
    budget_default = max(64, min(8192, budget_default))
    pool_default = _settings_positive_int(
        settings_data, ("candidate_pool_size",), 20
    )
    pool_default = max(1, min(100, pool_default))

    with st.expander("Advanced options", expanded=False):
        skip_generation = st.checkbox(
            "Retrieval-Only Mode (Skip LLM Generation)",
            value=False,
            help="Return the assembled context without calling the LLM provider.",
        )
        if method_key == "acwm":
            override_budget = st.checkbox(
                "Override B(q)",
                value=False,
                key="acwm_override_budget_enabled",
            )
            budget_override = st.number_input(
                "Budget Override B(q)",
                min_value=64,
                max_value=8192,
                step=64,
                value=budget_default,
                key="acwm_budget_override",
            )
            override_pool = st.checkbox(
                "Override candidate pool",
                value=False,
                key="acwm_override_pool_enabled",
            )
            candidate_pool_size = st.number_input(
                "Top-k Candidates",
                min_value=1,
                max_value=100,
                step=1,
                value=pool_default,
                key="acwm_candidate_pool_override",
            )
            st.caption(
                "Per-query overrides apply only to ACWM and are recorded in "
                "the trace metadata."
            )
        else:
            st.caption("Per-query overrides apply to ACWM only.")
        st.caption(
            "Conditional compression cannot be forced: ACWM compresses only "
            "when the selected context exceeds B(q)."
        )

    show_result = True
    if submitted:
        cleaned = str(question or "").strip()
        if not cleaned:
            st.warning("Enter a question first.")
            show_result = False
        else:
            query_kwargs: Dict[str, Any] = {
                "method": method_key,
                "skip_generation": bool(skip_generation),
            }
            if method_key == "acwm":
                if override_budget:
                    budget_value = _number(budget_override)
                    if budget_value is not None:
                        query_kwargs["budget_override"] = int(round(budget_value))
                if override_pool:
                    pool_value = _number(candidate_pool_size)
                    if pool_value is not None:
                        query_kwargs["candidate_pool_size"] = int(round(pool_value))

            with _loading_cycle(
                "Running {method}…".format(method=_method_label(method_key))
            ):
                result = client.query(cleaned, **query_kwargs)
            if result.ok:
                if isinstance(result.data, Mapping):
                    st.session_state[LAST_QUERY_KEY] = result.data
                    record_trace_in_session(st.session_state, result.data)
                else:
                    st.error("The backend returned an unexpected response payload.")
                    show_result = False
            else:
                show_result = False
                if result.status_code == 400:
                    st.warning(result.error_text())
                    st.info(
                        "Click + in the question bar (or open Documents) to upload "
                        "at least one document, then ask again."
                    )
                else:
                    render_error(result)

    if show_result:
        stored = st.session_state.get(LAST_QUERY_KEY)
        if isinstance(stored, Mapping):
            st.divider()
            render_query_result(stored)
            if st.button("Clear result", key="acwm_clear_result"):
                if LAST_QUERY_KEY in st.session_state:
                    del st.session_state[LAST_QUERY_KEY]
                st.rerun()
        else:
            st.caption(
                "No query has been run yet. Upload a document with + and ask a "
                "question to see the answer here."
            )


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
