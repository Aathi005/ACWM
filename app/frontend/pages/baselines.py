"""Baselines page: benchmark controls and (from Phase 6) measured metrics."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import ACWMClient, APIResult, get_client  # noqa: E402
from app.frontend.components.layout import render_error, render_page_header  # noqa: E402
from app.frontend.components.status import render_offline_banner  # noqa: E402

#: Shown when the backend reports that the benchmark harness is not ready.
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


def benchmark_unavailable(result: APIResult) -> bool:
    """Return ``True`` when the backend reports the harness is not implemented."""
    return (not result.ok) and result.status_code == 501


def _as_mapping(value: Any) -> Mapping[str, Any]:
    """Return *value* as a mapping, or an empty mapping."""
    return value if isinstance(value, Mapping) else {}


def render_measured_results(payload: Mapping[str, Any]) -> None:
    """Render only metrics the backend actually returned (no placeholders)."""
    st.subheader("Measured results")
    results = _as_mapping(payload.get("results"))
    num_queries = payload.get("num_queries")
    st.caption(
        "Measured by the backend on {count} quer{plural}. Values are shown exactly "
        "as returned; metrics the backend marks unavailable are omitted rather "
        "than filled with placeholders.".format(
            count=num_queries if num_queries is not None else "the requested number of",
            plural="y" if num_queries == 1 else "ies",
        )
    )

    rows: List[Dict[str, Any]] = []
    for method_name, metrics in results.items():
        if not isinstance(metrics, Mapping):
            continue
        row: Dict[str, Any] = {
            "Method": str(metrics.get("method_name") or method_name)
        }
        for key, label in _METRIC_LABELS:
            value = metrics.get(key)
            if value is not None:
                row[label] = value
        unavailable = metrics.get("unavailable_metrics")
        if isinstance(unavailable, (list, tuple)) and unavailable:
            row["Unavailable metrics"] = ", ".join(str(item) for item in unavailable)
        rows.append(row)

    if not rows:
        st.info("The backend returned no measured metrics for this run.")
        return
    st.dataframe(rows, hide_index=True)


def render(client: ACWMClient) -> None:
    """Render the baselines / benchmark page."""
    render_page_header(
        "Baselines & benchmarks",
        "Compare ACWM with fixed-context baselines. Metrics are only ever shown "
        "when the evaluation harness has measured them.",
    )

    health_result = client.health()
    if not health_result.ok:
        render_offline_banner(health_result)

    with st.expander("Baselines and metrics", expanded=False):
        st.markdown(
            "**Baselines:** fixed top-k retrieval, full-context input, re-ranked "
            "retrieval, fixed-context compression, and ACWM.\n\n"
            "**Metrics:** answer relevance, faithfulness, evidence coverage, "
            "Recall@5, context tokens, latency (ms) and token reduction (%)."
        )

    with st.form("benchmark_form"):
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
        submitted = st.form_submit_button("Run benchmark")

    if not submitted:
        return

    with st.spinner("Requesting benchmark results…"):
        result = client.benchmark(
            methods=list(methods) if methods else None,
            num_samples=int(num_samples),
            dataset_split=str(dataset_split or "dev"),
        )

    if benchmark_unavailable(result):
        st.info(BENCHMARK_PHASE6_NOTICE)
    elif not result.ok:
        render_error(result)
    elif isinstance(result.data, Mapping):
        render_measured_results(result.data)
    else:
        st.error("The backend returned an unexpected benchmark payload.")


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
