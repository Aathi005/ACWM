"""Inspection page: the recorded ACWM trace for the last query."""

from __future__ import annotations

import json
import sys
from html import escape as _escape_html
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import (  # noqa: E402
    ACWMClient,
    get_client,
    result_method,
)
from app.frontend.components.charts import (  # noqa: E402
    METHOD_LABELS,
    budget_vs_actual_figure,
    mmr_figure,
    relevance_breakdown_figure,
)
from app.frontend.components.layout import (  # noqa: E402
    method_display_label,
    method_stage_flags,
    render_error,
    render_page_header,
    render_page_link,
)
from app.frontend.components.status import render_offline_banner  # noqa: E402
from app.frontend.components.tables import (  # noqa: E402
    render_assembled_passages_table,
    render_assembled_provenance,
    render_passages_table,
    render_scoring_table,
)
from app.frontend.components.trace import (  # noqa: E402
    LAST_QUERY_KEY,
    TRACE_HISTORY_KEY,
    funnel_summary,
    query_latency_ms,
    record_trace_in_session,
    trace_entries,
    trace_label,
    trace_payload,
)

#: Compact labels for the 8-stage pipeline trace ribbon.
_TRACE_STAGES: Tuple[str, ...] = (
    "Query analysis",
    "Adaptive budget",
    "Retrieval",
    "Hybrid ranking",
    "MMR selection",
    "Budget check",
    "Compression",
    "Assembly & answer",
)

#: Generic probe question used by the empty-state shortcut.
QUICK_PROBE_QUESTION = "What dataset was used for the evaluation?"


def _as_mapping(value: Any) -> Mapping[str, Any]:
    """Return *value* as a mapping, or an empty mapping."""
    return value if isinstance(value, Mapping) else {}


def _as_list(value: Any) -> Sequence[Any]:
    """Return *value* as a sequence, or an empty list."""
    return value if isinstance(value, (list, tuple)) else []


def _text(value: Any, fallback: str = "—") -> str:
    """Return *value* as display text."""
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


def _number(value: Any) -> Optional[float]:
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


def _method_label(method: Any) -> str:
    """Return a compact display label for *method* (never empty)."""
    key = str(method or "").strip().lower()
    if not key:
        return "not reported by the backend"
    return METHOD_LABELS.get(key) or method_display_label(key)


def _chip(label: str, variant: str = "") -> str:
    """Return a styled chip span; *label* is escaped."""
    classes = "acwm-chip" + (" acwm-chip-" + variant if variant else "")
    return '<span class="{cls}">{label}</span>'.format(
        cls=classes, label=_escape_html(str(label))
    )


def _trace_card_html(
    question: Any,
    method_name: str,
    flags: Mapping[str, bool],
    context_tokens: Any,
    analysis: Mapping[str, Any],
) -> str:
    """Render the recorded query and method context as a hero card."""
    chips: List[str] = [_chip(method_name, "method")]
    if context_tokens is not None:
        chips.append(_chip("{value} tokens".format(value=_text(context_tokens))))
    if analysis.get("query_type"):
        chips.append(
            _chip("Query type: {value}".format(value=_text(analysis.get("query_type"))))
        )
    if flags.get("query_analysis_display_only"):
        chips.append(_chip("query analysis: diagnostic only", "dim"))
    return (
        '<div class="acwm-answer-card acwm-trace-card">'
        '<div class="acwm-answer-top">' + "".join(chips) + "</div>"
        '<div class="acwm-trace-label">Recorded query</div>'
        '<div class="acwm-trace-question">{question}</div>'
        "</div>"
    ).format(question=_escape_html(_text(question, "(not reported)")))


def _funnel_html(payload: Mapping[str, Any], flags: Mapping[str, bool]) -> str:
    """Return the retrieval-funnel summary strip for one trace.

    Wording is method-honest: ACWM shows the MMR-selected funnel and adaptive
    budget pair, retrieval baselines omit MMR wording, and full-context reports
    the corpus instead of a retrieval funnel.
    """
    summary = funnel_summary(payload, flags)

    def _value(value: Any) -> str:
        return "—" if value is None else str(value)

    retrieved_text = _value(summary["retrieved"])
    selected_text = _value(summary["selected"])
    assembled_text = _value(summary["assembled"])
    context_text = _value(summary["context_tokens"])
    budget_text = _value(summary["budget_tokens"])
    corpus_text = _value(summary["corpus_chunks"])

    arrow = '<span class="acwm-funnel-arrow" aria-hidden="true">→</span>'
    triggered = "Triggered" if summary["compression_triggered"] else "Skipped"

    if not summary["uses_retrieval"]:
        line_html = (
            '<div class="acwm-funnel-step">'
            "Full corpus: {corpus} chunks · Context: {context} tok · "
            "Compression: n/a"
            "</div>"
        ).format(corpus=_escape_html(corpus_text), context=_escape_html(context_text))
    elif summary["uses_mmr"] and summary["uses_adaptive_budget"]:
        segments = [
            "k={retrieved} Retrieved".format(retrieved=retrieved_text),
            "{selected} MMR Selected".format(selected=selected_text),
            "{assembled} Context Passages ({context} / {budget} tok)".format(
                assembled=assembled_text,
                context=context_text,
                budget=budget_text,
            ),
        ]
        joined = (" {arrow} ".format(arrow=arrow)).join(
            _escape_html(segment) for segment in segments
        )
        line_html = (
            '<div class="acwm-funnel-step">'
            "{joined} · Compression: {compression}"
            "</div>"
        ).format(joined=joined, compression=_escape_html(triggered))
    else:
        segments = [
            "k={retrieved} Retrieved".format(retrieved=retrieved_text),
            "{selected} Selected".format(selected=selected_text),
            "{assembled} Context Passages ({context} tok)".format(
                assembled=assembled_text, context=context_text
            ),
        ]
        joined = (" {arrow} ".format(arrow=arrow)).join(
            _escape_html(segment) for segment in segments
        )
        if summary["uses_compression"]:
            compression_text = triggered
        else:
            compression_text = "n/a"
        line_html = (
            '<div class="acwm-funnel-step">'
            "{joined} · Compression: {compression}"
            "</div>"
        ).format(
            joined=joined, compression=_escape_html(compression_text)
        )

    meta_bits: List[str] = []
    total_ms = summary["total_ms"]
    if total_ms is not None:
        meta_bits.append("total latency {value:.1f} ms".format(value=total_ms))
    meta_html = (
        '<div class="acwm-funnel-meta">{text}</div>'.format(
            text=_escape_html(" · ".join(meta_bits))
        )
        if meta_bits
        else ""
    )

    stage_parts = [
        "{label} {value:.1f} ms".format(label=label, value=value)
        for label, value in summary["stage_ms"]
    ]
    latency_html = (
        '<div class="acwm-funnel-latency">{text}</div>'.format(
            text=_escape_html(" · ".join(stage_parts))
        )
        if stage_parts
        else '<div class="acwm-funnel-latency">Per-stage timings are not '
        "reported for this method.</div>"
    )

    return (
        '<div class="acwm-funnel">'
        + line_html
        + meta_html
        + latency_html
        + "</div>"
    )


def _trace_stage_states(
    flags: Mapping[str, bool],
    compression: Mapping[str, Any],
    method: str,
) -> List[str]:
    """Return the trace-ribbon state of each stage for the executed method.

    ``active`` means the stage ran; ``standby`` means the stage belongs to the
    method but was not triggered (or is diagnostic only); ``off`` means the
    method does not use that stage at all.
    """
    adaptive = bool(flags.get("uses_adaptive_budget"))
    compression_used = bool(flags.get("uses_compression"))
    compression_ran = compression_used and bool(compression.get("was_compressed"))
    retrieval_on = str(method or "").strip().lower() != "full_context"
    return [
        "standby" if flags.get("query_analysis_display_only") else "active",
        "active" if adaptive else "off",
        "active" if retrieval_on else "off",
        "active" if flags.get("uses_hybrid_ranking") else "off",
        "active" if flags.get("uses_mmr") else "off",
        "active" if adaptive else "off",
        "active" if compression_ran else ("standby" if compression_used else "off"),
        "active",
    ]


def render_trace_ribbon(
    method: str,
    flags: Mapping[str, bool],
    compression: Mapping[str, Any],
) -> None:
    """Render the 8-stage execution ribbon for the inspected query."""
    states = _trace_stage_states(flags, compression, method)
    steps: List[str] = []
    for index, (label, state) in enumerate(zip(_TRACE_STAGES, states), 1):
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
    st.caption("Executed pipeline — stages for this method")
    st.markdown(
        '<div class="acwm-ribbon">' + "".join(steps) + "</div>" + legend,
        unsafe_allow_html=True,
    )


def _rank_key(passage: Mapping[str, Any]) -> Any:
    """Sort key placing ``selection_rank`` in ascending order, missing last."""
    rank = passage.get("selection_rank")
    try:
        return (0, int(rank))
    except (TypeError, ValueError):
        return (1, 0)


def ordered_selected(passages: Sequence[Any]) -> List[Mapping[str, Any]]:
    """Return selected passages in ``selection_rank`` order."""
    rows = [passage for passage in passages if isinstance(passage, Mapping)]
    return sorted(rows, key=_rank_key)


def render_query_analysis(
    analysis: Mapping[str, Any],
    display_only: bool = False,
) -> None:
    """Render the query-analysis stage output."""
    st.subheader("Query analysis")
    if display_only:
        st.caption(
            "Diagnostic only: this method did not use query analysis to select "
            "its context."
        )
    columns = st.columns(4)
    columns[0].metric("Query type", _text(analysis.get("query_type")))
    columns[1].metric("Complexity", _text(analysis.get("complexity_score")))
    columns[2].metric("Confidence", _text(analysis.get("confidence")))
    columns[3].metric("Estimated passages", _text(analysis.get("estimated_passages")))
    if analysis.get("evidence_requirement"):
        st.caption(
            "Evidence requirement: {value}".format(
                value=str(analysis.get("evidence_requirement"))
            )
        )


def render_budget(
    budget: Mapping[str, Any],
    context_tokens: Any,
    is_adaptive: bool = True,
) -> None:
    """Render the adaptive budget versus the actual context size.

    ``is_adaptive`` is ``False`` for baselines whose ``metadata`` reports
    ``method_uses_adaptive_budget=false``; the values are then labelled as
    diagnostics instead of being presented as this method's budget.
    """
    st.subheader("Adaptive context budget")
    if not is_adaptive:
        st.caption(
            "Diagnostic only: this method does not use an adaptive context budget. "
            "Any value below comes from the backend's display-only estimate."
        )
    columns = st.columns(4)
    columns[0].metric("Budget B(q)", _text(budget.get("budget_tokens")))
    columns[1].metric("Budget min", _text(budget.get("budget_min")))
    columns[2].metric("Budget max", _text(budget.get("budget_max")))
    columns[3].metric("Actual context", _text(context_tokens))

    st.plotly_chart(
        budget_vs_actual_figure(
            _number(budget.get("budget_tokens")) or 0.0,
            _number(context_tokens) or 0.0,
        ),
        use_container_width=True,
    )
    if budget.get("reason"):
        st.caption("Budget rationale: {reason}".format(reason=str(budget.get("reason"))))
    if budget.get("adjustment") is not None:
        st.caption(
            "Budget adjustment f(q) = {value}".format(value=str(budget.get("adjustment")))
        )


def _yes_no(value: Any) -> str:
    """Return Yes/No for a reported boolean, or ``—`` when absent."""
    if value is None:
        return "—"
    return "Yes" if bool(value) else "No"


def render_compression(compression: Mapping[str, Any], is_used: bool = True) -> None:
    """Render the conditional compression stage output."""
    st.subheader("Conditional extractive compression")
    if not is_used:
        st.caption(
            "This method does not use conditional extractive compression; no "
            "compression metrics are shown."
        )
        return
    st.caption(
        "Compression runs only when the selected context exceeds B(q). When the "
        "context already fits the budget, was_compressed is false and no sentences "
        "are removed."
    )
    columns = st.columns(4)
    columns[0].metric("Compressed", _yes_no(compression.get("was_compressed")))
    columns[1].metric(
        "Original tokens", _text(compression.get("original_tokens"))
    )
    columns[2].metric(
        "Compressed tokens", _text(compression.get("compressed_tokens"))
    )
    columns[3].metric(
        "Compression ratio", _text(compression.get("compression_ratio"))
    )

    counts = st.columns(2)
    counts[0].metric(
        "Retained sentences", _text(compression.get("retained_sentences"))
    )
    counts[1].metric("Removed sentences", _text(compression.get("removed_count")))


def _select_trace_payload() -> Optional[Mapping[str, Any]]:
    """Pick the trace payload to inspect from session state, or ``None``.

    The most recent ``/query`` payload recorded on the Ask page is the default.
    When the Ask page recorded a multi-entry history, a selector lets the user
    replay any of those recorded traces.
    """
    state = st.session_state
    history = trace_entries(state.get(TRACE_HISTORY_KEY))
    legacy = state.get(LAST_QUERY_KEY)

    options: List[Tuple[str, Mapping[str, Any]]] = []
    skip_legacy_duplicate = False
    if isinstance(legacy, Mapping):
        legacy_label = trace_label(
            {
                "recorded_at": None,
                "query": legacy.get("query"),
                "method": result_method(legacy),
                "latency_ms": query_latency_ms(legacy),
            }
        )
        options.append((legacy_label, legacy))
        skip_legacy_duplicate = True

    for entry in history:
        payload = trace_payload(entry)
        if not payload:
            continue
        if skip_legacy_duplicate:
            skip_legacy_duplicate = False
            if payload == legacy:
                continue
        options.append((trace_label(entry), payload))

    if not options:
        return None

    selected = st.selectbox(
        "Trace Selector",
        list(range(len(options))),
        format_func=lambda index: options[index][0],
        key="acwm_trace_selector",
    )
    try:
        choice = int(selected)
    except (TypeError, ValueError):
        choice = 0
    if choice < 0 or choice >= len(options):
        choice = 0
    return options[choice][1]


def _render_empty_state(client: ACWMClient) -> None:
    """Render an actionable empty state when no query trace is recorded."""
    st.markdown(
        '<div class="acwm-empty-state">'
        '<div class="acwm-empty-title">No query trace recorded</div>'
        '<div class="acwm-empty-text">'
        "Run a query on the Ask page, or run a quick probe query here to record "
        "one trace of the ACWM pipeline."
        "</div></div>",
        unsafe_allow_html=True,
    )
    if st.button(
        "Run Quick Probe Query", type="primary", key="acwm_quick_probe_button"
    ):
        _run_quick_probe(client)
    render_page_link("pages/ask.py", "Go to Ask →")


def _run_quick_probe(client: ACWMClient) -> None:
    """Execute one generic probe query and store its trace."""
    query_fn = getattr(client, "query", None)
    if not callable(query_fn):
        st.caption(
            "Quick probe is unavailable in this session; open the Ask page to "
            "run a query."
        )
        return
    with st.spinner("Running quick probe query…"):
        result = query_fn(
            QUICK_PROBE_QUESTION, method="acwm", skip_generation=True
        )
    if result.ok:
        if isinstance(result.data, Mapping):
            st.session_state[LAST_QUERY_KEY] = result.data
            record_trace_in_session(st.session_state, result.data)
            st.rerun()
        else:
            st.error("The backend returned an unexpected response payload.")
        return
    if result.status_code == 400:
        st.warning(result.error_text())
        st.info(
            "Upload at least one document on the Documents page before running a "
            "probe query."
        )
    else:
        render_error(result)


def _render_trace_exports(payload: Mapping[str, Any], context_text: Any) -> None:
    """Offer the assembled prompt and the raw trace JSON for copying/export."""
    with st.expander("Copy Assembled Prompt", expanded=False):
        if context_text and str(context_text).strip():
            st.code(str(context_text))
        else:
            st.caption("The backend returned no assembled context text for this query.")

    with st.expander("Export Trace JSON", expanded=False):
        st.caption(
            "Exports this trace payload exactly as recorded from the backend."
        )
        st.download_button(
            "Export Trace JSON",
            data=json.dumps(payload, indent=2, sort_keys=True, default=str),
            file_name="acwm_trace.json",
            mime="application/json",
            key="acwm_export_trace_json",
        )


def render(client: ACWMClient) -> None:
    """Render the pipeline inspection page for the last query."""
    render_page_header(
        "Pipeline inspection",
        "Trace the last query through the stages the selected method actually "
        "runs, then check the final assembled context in document order.",
    )

    health_result = client.health()
    if not health_result.ok:
        render_offline_banner(health_result)

    payload = _select_trace_payload()
    if not isinstance(payload, Mapping):
        _render_empty_state(client)
        return

    question = payload.get("query")
    metadata = _as_mapping(payload.get("metadata"))
    method = result_method(payload)
    flags = method_stage_flags(metadata, method)
    method_name = _method_label(method)

    analysis = _as_mapping(payload.get("query_analysis"))
    budget = _as_mapping(payload.get("budget_estimate"))
    candidates = _as_list(payload.get("candidates"))
    selected = ordered_selected(_as_list(payload.get("selected_passages")))
    compression = _as_mapping(payload.get("compression"))
    context_tokens = payload.get("context_tokens")
    assembled_ids = _as_list(payload.get("assembled_passage_ids"))
    assembled_passages = _as_list(payload.get("assembled_passages"))
    compression_triggered = bool(compression.get("was_compressed"))
    # ACWM metadata reports selection overflow as ``over_budget`` (whether the
    # selected context reached/exceeded B(q)); older payloads may also carry a
    # dedicated ``budget_halt`` flag.  Never infer it for methods without MMR or
    # an adaptive budget.
    raw_halt = metadata.get("budget_halt")
    budget_halt = False
    if isinstance(raw_halt, bool):
        budget_halt = raw_halt
    elif flags.get("uses_adaptive_budget") and flags.get("uses_mmr"):
        if metadata.get("over_budget") is True:
            budget_halt = True
        else:
            selection_tokens = _number(metadata.get("selection_tokens"))
            budget_tokens = _number(budget.get("budget_tokens"))
            if (
                selection_tokens is not None
                and budget_tokens is not None
                and budget_tokens > 0
            ):
                budget_halt = selection_tokens >= budget_tokens

    st.markdown(
        _trace_card_html(
            question,
            method_name,
            flags,
            context_tokens,
            analysis,
        ),
        unsafe_allow_html=True,
    )
    st.markdown(_funnel_html(payload, flags), unsafe_allow_html=True)
    render_trace_ribbon(method, flags, compression)
    st.divider()

    render_query_analysis(
        analysis, display_only=bool(flags.get("query_analysis_display_only"))
    )
    st.divider()

    render_budget(
        budget,
        context_tokens,
        is_adaptive=bool(flags.get("uses_adaptive_budget")),
    )
    st.divider()

    st.subheader("Hybrid relevance ranking")
    if flags.get("uses_hybrid_ranking"):
        st.caption(
            "{count} candidate passage(s) were scored.".format(count=len(candidates))
        )
        st.plotly_chart(relevance_breakdown_figure(candidates), use_container_width=True)
    else:
        st.caption("This method does not use hybrid relevance ranking.")
    st.divider()

    st.subheader("MMR diversity selection")
    if flags.get("uses_mmr"):
        st.caption("{count} passage(s) were selected.".format(count=len(selected)))
        st.plotly_chart(mmr_figure(selected), use_container_width=True)
    else:
        st.caption("This method does not use MMR selection.")
        st.caption("No MMR scores exist for this method, so none are plotted.")
    st.divider()

    render_compression(compression, is_used=bool(flags.get("uses_compression")))
    st.divider()

    st.subheader("Per-chunk scoring anatomy")
    st.caption(
        "Relevance, lexical, informativeness, hybrid and MMR columns exactly as "
        "reported by the backend; metrics a method did not report show —."
    )
    render_scoring_table(
        candidates,
        selected,
        assembled_passages,
        flags,
        compression_triggered=compression_triggered,
        budget_halt=budget_halt,
    )
    if flags.get("uses_mmr"):
        st.caption(
            "ACWM keeps the boundary passage when MMR reaches B(q); overflow is "
            'handed to Stage 7 compression. "Pruned by MMR" passages were not '
            "selected before the MMR budget stop."
        )
    st.divider()

    st.subheader("Selected passages (selection / rank order)")
    st.caption(
        "Passages in the order this method selected them (selection_rank). The "
        "final prompt below is reordered into document order by the backend."
    )
    render_passages_table(selected)
    st.divider()

    st.subheader("Final assembled context (document order)")
    st.caption(
        "Stage-8 assembly: rows follow the backend's assembled_passage_ids in "
        "order, joined to assembled_passages. Document position 1 is the first "
        "passage in the assembled context; selection rank shows where the same "
        "passage appeared in the selection order."
    )
    render_assembled_passages_table(assembled_passages, assembled_ids)

    st.subheader("Assembled context provenance")
    st.caption(
        "Per-passage provenance cards in final document order. A passage is "
        "labelled Compressed only when compression ran and reduced its token count."
    )
    render_assembled_provenance(
        assembled_passages,
        assembled_ids,
        candidates,
        selected,
        compression_triggered=compression_triggered,
        uses_compression=bool(flags.get("uses_compression")),
    )

    _render_trace_exports(payload, payload.get("context_text"))

    latency = query_latency_ms(payload)
    if latency is not None:
        st.caption("Measured total query latency: {value:.1f} ms".format(value=latency))


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
