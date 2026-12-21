"""Baselines page: run the live evaluation benchmark and show its metrics.

Every number rendered here comes from the backend's ``POST /benchmark``
response.  Nothing is estimated, pre-recorded or hard-coded: if the backend
does not measure a metric, it is omitted (or listed in ``unavailable_metrics``)
rather than filled with a placeholder.
"""

from __future__ import annotations

import sys
from html import escape as _escape_html
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import (  # noqa: E402
    ACWMClient,
    APIResult,
    benchmark_integrity_warnings,
    get_client,
)
from app.frontend.components.charts import (  # noqa: E402
    METHOD_LABELS,
    METHOD_ORDER,
    context_tokens_figure,
    latency_figure,
    recall_at_5_figure,
    token_reduction_figure,
)
from app.frontend.components.layout import render_error, render_page_header  # noqa: E402
from app.frontend.components.status import render_offline_banner  # noqa: E402

#: Legacy notice kept for compatibility; only used on a defensive HTTP 501.
BENCHMARK_PHASE6_NOTICE = "Benchmark runner will be enabled in Phase 6"

METHOD_OPTIONS: Tuple[str, ...] = (
    "acwm",
    "fixed_topk",
    "full_context",
    "reranked",
    "fixed_compression",
)

_METRIC_LABELS: Tuple[Tuple[str, str], ...] = (
    ("answer_relevance", "Answer relevance"),
    ("faithfulness", "Faithfulness"),
    ("evidence_coverage", "Evidence coverage"),
    ("recall_at_5", "Recall@5"),
    ("context_tokens", "Context tokens"),
    ("latency_ms", "Latency (ms)"),
    ("token_reduction_pct", "Token reduction (%)"),
)

#: Comparison guide shown above the benchmark form: (icon, label, text, tag).
_METHOD_GUIDE_CARDS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "🤖",
        "ACWM",
        "The full eight-stage pipeline: adaptive budget, over-provisioned "
        "retrieval, hybrid ranking, MMR selection and conditional compression.",
        "full pipeline",
    ),
    (
        "📚",
        "Fixed top-k",
        "Dense retrieval of the top 5 passages with no hybrid ranking, MMR, "
        "adaptive budget or compression.",
        "baseline",
    ),
    (
        "🗂️",
        "Full context",
        "Sends the entire indexed corpus to the LLM without selection or "
        "budgeting.",
        "baseline",
    ),
    (
        "⚖️",
        "Re-ranked",
        "Retrieves a candidate pool, applies hybrid relevance ranking and keeps "
        "the top 5 passages.",
        "baseline",
    ),
    (
        "✂️",
        "Fixed compression",
        "Hybrid top-10 passages compressed at a fixed 512-token budget.",
        "baseline",
    ),
)

#: Run provenance keys rendered in the metadata expander (label, key).
_METADATA_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("Run id", "run_id"),
    ("Timestamp", "timestamp"),
    ("LLM provider", "llm_provider"),
    ("Mock LLM", "is_mock"),
    ("Embedding model", "embedding_model"),
    ("Fallback embeddings", "embedding_fallback"),
    ("Chunk size", "chunk_size"),
    ("Chunk overlap", "chunk_overlap"),
    ("Seed", "seed"),
    ("Source", "source"),
    ("Dataset split", "dataset_split"),
    ("Corpus chunks", "corpus_chunk_count"),
)


def benchmark_unavailable(result: APIResult) -> bool:
    """Return ``True`` when the backend reports the harness is not implemented."""
    return (not result.ok) and result.status_code == 501


def _as_mapping(value: Any) -> Mapping[str, Any]:
    """Return *value* as a mapping, or an empty mapping."""
    return value if isinstance(value, Mapping) else {}


def _text(value: Any, fallback: str = "?") -> str:
    """Return *value* as display text."""
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


def _chip(label: str, variant: str = "") -> str:
    """Return a styled chip span; *label* is escaped."""
    classes = "acwm-chip" + (" acwm-chip-" + variant if variant else "")
    return '<span class="{cls}">{label}</span>'.format(
        cls=classes, label=_escape_html(str(label))
    )


def _info_card_html(icon: str, title: str, body: str, tag: str = "") -> str:
    """Render one styled guide card using the evaluation-card classes."""
    tag_html = (
        '<div class="acwm-eval-tag">{tag}</div>'.format(tag=_escape_html(tag))
        if tag
        else ""
    )
    return (
        '<div class="acwm-eval-card">'
        '<div class="acwm-eval-card-head">'
        '<span class="acwm-eval-icon" aria-hidden="true">{icon}</span>'
        '<span class="acwm-eval-title">{title}</span>'
        "</div>"
        '<div class="acwm-eval-body">{body}</div>'
        "{tag}"
        "</div>"
    ).format(
        icon=_escape_html(icon),
        title=_escape_html(title),
        body=_escape_html(body),
        tag=tag_html,
    )


def _callout_html(icon: str, title: str, text: str) -> str:
    """Render a highlighted callout."""
    return (
        '<div class="acwm-eval-callout">'
        '<span class="acwm-eval-callout-icon" aria-hidden="true">{icon}</span>'
        "<div>"
        '<div class="acwm-eval-callout-title">{title}</div>'
        '<div class="acwm-eval-callout-text">{text}</div>'
        "</div></div>"
    ).format(
        icon=_escape_html(icon),
        title=_escape_html(title),
        text=_escape_html(text),
    )


def _overview_html(health: Mapping[str, Any], online: bool) -> str:
    """Render workspace context chips for the baselines page."""
    chips: List[str] = []
    if online and health:
        docs = health.get("documents_indexed")
        chunks = health.get("total_chunks")
        if docs is not None or chunks is not None:
            chips.append(
                _chip(
                    "📄 Corpus: {docs} document(s) · {chunks} chunk(s)".format(
                        docs=_text(docs, "?"), chunks=_text(chunks, "?")
                    )
                )
            )
        embedding = health.get("embedding_model")
        if embedding:
            chips.append(_chip("🧠 Embeddings: {model}".format(model=_text(embedding))))
        provider = health.get("llm_provider")
        if provider:
            available = health.get("llm_available")
            if available is True:
                chips.append(
                    _chip(
                        "🔌 LLM: {provider} · available".format(
                            provider=_text(provider)
                        ),
                        "ok",
                    )
                )
            elif available is False:
                chips.append(
                    _chip(
                        "🔌 LLM: {provider} · unavailable".format(
                            provider=_text(provider)
                        ),
                        "warn",
                    )
                )
            else:
                chips.append(
                    _chip("🔌 LLM: {provider}".format(provider=_text(provider)))
                )
    if not chips:
        chips.append(
            _chip("✅ Backend online", "ok")
            if online
            else _chip("🔌 Backend offline", "warn")
        )
    chips.append(_chip("📏 Every metric measured live"))
    return '<div class="acwm-chip-row">' + "".join(chips) + "</div>"


def _method_guide_html() -> str:
    """Render the five comparison methods as guide cards."""
    return (
        '<div class="acwm-eval-grid">'
        + "".join(_info_card_html(*card) for card in _METHOD_GUIDE_CARDS)
        + "</div>"
    )


def _result_summary_html(payload: Mapping[str, Any]) -> str:
    """Render measured-run provenance chips (values only from the payload)."""
    metadata = _as_mapping(payload.get("metadata"))
    chips: List[str] = []
    num_queries = payload.get("num_queries")
    if num_queries is not None:
        chips.append(_chip("🧾 Queries evaluated: {value}".format(value=_text(num_queries))))
    provider = metadata.get("llm_provider")
    if provider:
        is_mock = metadata.get("is_mock")
        label = "🔌 LLM: {provider}".format(provider=_text(provider))
        if isinstance(is_mock, bool):
            label += " · mock run" if is_mock else " · live model"
        chips.append(_chip(label, "warn" if is_mock is True else ""))
    if metadata.get("embedding_fallback") is True:
        chips.append(_chip("⚠️ Fallback embeddings in use", "warn"))
    seed = metadata.get("seed")
    if seed is not None:
        chips.append(_chip("🌱 Seed: {value}".format(value=_text(seed))))
    source = metadata.get("source")
    if source:
        chips.append(_chip("📥 Source: {value}".format(value=_text(source))))
    if not chips:
        return ""
    return '<div class="acwm-chip-row">' + "".join(chips) + "</div>"


def _ordered_method_names(results: Mapping[str, Any]) -> List[str]:
    """Canonical method order first, then any unexpected methods alphabetically."""
    names = [name for name in METHOD_ORDER if name in results]
    extra = sorted(
        str(name) for name in results.keys() if str(name) not in METHOD_ORDER
    )
    return names + extra


def results_table_rows(results: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Build display rows that only ever contain backend-measured values.

    ``None`` metrics are omitted (never rendered as ``0``) and the backend's
    ``unavailable_metrics`` list is preserved verbatim so a missing measurement
    is visible instead of silently disappearing.
    """
    if not isinstance(results, Mapping):
        return []

    rows: List[Dict[str, Any]] = []
    for name in _ordered_method_names(results):
        metrics = results.get(name)
        if not isinstance(metrics, Mapping):
            continue
        row: Dict[str, Any] = {
            "Method": METHOD_LABELS.get(
                name, str(metrics.get("method_name") or name)
            )
        }
        for key, label in _METRIC_LABELS:
            value = metrics.get(key)
            if value is not None:
                row[label] = value
        unavailable = metrics.get("unavailable_metrics")
        if isinstance(unavailable, (list, tuple)):
            row["Unavailable metrics"] = (
                ", ".join(str(item) for item in unavailable) if unavailable else "none"
            )
        rows.append(row)
    return rows


# ── Integrity / provenance rendering ──────────────────────────────
def render_integrity_warnings(payload: Mapping[str, Any]) -> None:
    """Render every scientifically-honest warning the payload justifies."""
    for warning in benchmark_integrity_warnings(payload):
        st.warning(warning)


def render_run_metadata(payload: Mapping[str, Any]) -> None:
    """Render the run provenance in a collapsed expander."""
    metadata = _as_mapping(payload.get("metadata"))
    lines: List[str] = []
    for label, key in _METADATA_FIELDS:
        value = metadata.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            value = "yes" if value else "no"
        lines.append("{label}: {value}".format(label=label, value=value))
    if not lines:
        st.caption("The backend did not return run metadata for this benchmark.")
        return
    with st.expander("Run metadata (provenance)", expanded=False):
        for line in lines:
            st.write(line)


def render_paper_reported_note(payload: Mapping[str, Any]) -> None:
    """Never present paper-reported reference values as measured data."""
    reported = payload.get("paper_reported")
    if reported is None:
        return
    if isinstance(reported, Mapping) and not reported:
        st.caption("No paper-reported values are used.")
        return
    if isinstance(reported, Mapping):
        st.caption(
            "The backend returned paper-reported reference values. They are not "
            "displayed as measured data and are never mixed with this run's "
            "metrics."
        )
        return
    st.caption("No paper-reported values are used.")


# ── Results rendering ────────────────────────────────────────────
def render_measured_results(payload: Mapping[str, Any]) -> None:
    """Render only metrics the backend actually returned (no placeholders)."""
    st.subheader("Measured results")
    results = _as_mapping(payload.get("results"))
    num_queries = payload.get("num_queries")
    if num_queries is None:
        st.caption(
            "The backend did not report how many queries were evaluated. Values "
            "are shown exactly as returned; unavailable metrics are omitted "
            "rather than filled with placeholders."
        )
    else:
        st.caption(
            "Measured by the backend on {count} quer{plural}. Values are shown "
            "exactly as returned; metrics the backend marks unavailable are "
            "omitted rather than filled with placeholders.".format(
                count=num_queries,
                plural="y" if num_queries == 1 else "ies",
            )
        )

    rows = results_table_rows(results)
    if not rows:
        st.info("The backend returned no measured metrics for this run.")
        return
    st.dataframe(rows, hide_index=True)


def render_benchmark_charts(results: Mapping[str, Any]) -> None:
    """Render the four comparison charts (missing values stay gaps)."""
    st.subheader("Comparison charts")
    if not isinstance(results, Mapping) or not results:
        st.info("The backend returned no method results to chart for this run.")
        return

    builders: Tuple[Tuple[str, Callable[[Mapping[str, Any]], Any]], ...] = (
        ("🪙 Context tokens", context_tokens_figure),
        ("📉 Token reduction (%)", token_reduction_figure),
        ("🎯 Recall@5", recall_at_5_figure),
        ("⏱️ Latency (ms)", latency_figure),
    )
    columns = st.columns(2)
    for index, (label, builder) in enumerate(builders):
        with columns[index % 2]:
            st.caption(label)
            st.plotly_chart(builder(results), use_container_width=True)


def render_benchmark_results(payload: Mapping[str, Any]) -> None:
    """Render a full ``/benchmark`` payload (warnings, charts, table, metadata)."""
    render_integrity_warnings(payload)
    summary = _result_summary_html(payload)
    if summary:
        st.markdown(summary, unsafe_allow_html=True)
    results = _as_mapping(payload.get("results"))
    render_benchmark_charts(results)
    render_measured_results(payload)
    render_paper_reported_note(payload)
    render_run_metadata(payload)


# ── Form + request ───────────────────────────────────────────────
def render_benchmark_form(form_key: str = "benchmark_form") -> Optional[Dict[str, Any]]:
    """Render the benchmark form; return the request parameters when submitted."""
    with st.form(form_key):
        st.markdown(
            '<div class="acwm-form-section">'
            '<span class="acwm-form-section-icon" aria-hidden="true">🧪</span>'
            "<div>"
            '<div class="acwm-form-section-title">Run configuration</div>'
            '<div class="acwm-form-section-desc">Pick the methods, query count and '
            "dataset source. Results are measured live and labelled with provider "
            "and provenance.</div>"
            "</div></div>",
            unsafe_allow_html=True,
        )
        methods = st.multiselect(
            "Methods to evaluate",
            list(METHOD_OPTIONS),
            default=list(METHOD_OPTIONS),
            help="Leave empty to let the backend use its default method list.",
        )
        num_samples = st.number_input(
            "Queries to evaluate",
            min_value=1,
            max_value=1000,
            value=10,
            step=1,
        )
        dataset_split = st.text_input("Dataset split", value="dev")
        use_builtin_fixture = st.checkbox(
            "Use built-in fixture",
            value=False,
            help=(
                "Evaluate a small built-in local fixture instead of the indexed "
                "corpus; requires no documents and no download."
            ),
        )
        seed = st.number_input(
            "Random seed (recorded provenance)",
            min_value=0,
            max_value=1000000,
            value=42,
            step=1,
        )
        submitted = st.form_submit_button("▶️ Run benchmark", type="primary")

    if not submitted:
        return None
    return {
        "methods": [str(method) for method in methods] if methods else None,
        "num_samples": int(num_samples),
        "dataset_split": str(dataset_split or "dev"),
        "use_builtin_fixture": bool(use_builtin_fixture),
        "seed": int(seed),
    }


def _request_benchmark(
    client: ACWMClient,
    params: Mapping[str, Any],
) -> APIResult:
    """Call ``POST /benchmark``, tolerating older client doubles."""
    seed = params.get("seed", 42)
    try:
        return client.benchmark(
            methods=params.get("methods"),
            num_samples=int(params.get("num_samples", 10)),
            dataset_split=str(params.get("dataset_split") or "dev"),
            use_builtin_fixture=bool(params.get("use_builtin_fixture", False)),
            seed=None if seed is None else int(seed),
        )
    except TypeError:
        # Test doubles / Phase-5 style clients may not accept the new keywords.
        return client.benchmark(
            methods=params.get("methods"),
            num_samples=int(params.get("num_samples", 10)),
            dataset_split=str(params.get("dataset_split") or "dev"),
        )


def run_benchmark(client: ACWMClient, params: Mapping[str, Any]) -> None:
    """Execute the benchmark and render its outcome honestly."""
    with st.spinner("Running the evaluation harness…"):
        result = _request_benchmark(client, params)

    if benchmark_unavailable(result):
        st.info(BENCHMARK_PHASE6_NOTICE)
        return
    if not result.ok:
        render_error(result)
        if result.status_code == 400:
            st.info(
                "Upload documents on the Documents page, or tick 'Use built-in "
                "fixture' to benchmark the small local fixture instead."
            )
        return
    if not isinstance(result.data, Mapping):
        st.error("The backend returned an unexpected benchmark payload.")
        return

    render_benchmark_results(result.data)


def render(client: ACWMClient) -> None:
    """Render the baselines / benchmark page."""
    render_page_header(
        "Baselines & benchmarks",
        "Run ACWM and the four baselines on the same corpus and compare the "
        "metrics the backend actually measures.",
    )

    health_result = client.health()
    online = bool(health_result.ok)
    health = _as_mapping(health_result.data) if online else {}
    if not online:
        render_offline_banner(health_result)

    st.markdown(_overview_html(health, online), unsafe_allow_html=True)
    st.markdown(
        _callout_html(
            "📏",
            "Measured live, never estimated",
            "Each run executes the selected methods on the same corpus and "
            "queries. The backend returns measured metrics exactly as computed; "
            "unavailable metrics are omitted rather than padded, and mock-"
            "provider or fallback-embedding runs stay clearly labelled.",
        ),
        unsafe_allow_html=True,
    )

    with st.expander("Methods in this comparison", expanded=False):
        st.markdown(_method_guide_html(), unsafe_allow_html=True)

    st.caption(
        "ACWM and the four baselines (fixed top-k, full context, re-ranked, "
        "fixed compression) run on the same corpus; every number below is "
        "measured live by the backend."
    )

    st.subheader("Run a benchmark")
    params = render_benchmark_form()
    if params is None:
        st.caption("Submit the form to execute the benchmark and show measured results.")
        return
    run_benchmark(client, params)


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
