"""Inspection page: the recorded ACWM trace for the last query."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Mapping, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import ACWMClient, get_client  # noqa: E402
from app.frontend.components.charts import (  # noqa: E402
    budget_vs_actual_figure,
    mmr_figure,
    relevance_breakdown_figure,
)
from app.frontend.components.layout import render_page_header  # noqa: E402
from app.frontend.components.status import render_offline_banner  # noqa: E402
from app.frontend.components.tables import render_passages_table  # noqa: E402

LAST_QUERY_KEY = "acwm_last_query"


def _as_mapping(value: Any) -> Mapping[str, Any]:
    """Return *value* as a mapping, or an empty mapping."""
    return value if isinstance(value, Mapping) else {}


def _as_list(value: Any) -> Sequence[Any]:
    """Return *value* as a sequence, or an empty list."""
    return value if isinstance(value, (list, tuple)) else []


def _text(value: Any, fallback: str = "?") -> str:
    """Return *value* as display text."""
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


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


def render_query_analysis(analysis: Mapping[str, Any]) -> None:
    """Render the query-analysis stage output."""
    st.subheader("Query analysis")
    columns = st.columns(4)
    columns[0].metric("Query type", _text(analysis.get("query_type")))
    columns[1].metric("Complexity", _text(analysis.get("complexity_score")))
    columns[2].metric("Confidence", _text(analysis.get("confidence")))
    columns[3].metric(
        "Estimated passages", _text(analysis.get("estimated_passages"), "—")
    )
    if analysis.get("evidence_requirement"):
        st.caption(
            "Evidence requirement: {value}".format(
                value=str(analysis.get("evidence_requirement"))
            )
        )


def render_budget(budget: Mapping[str, Any], context_tokens: int) -> None:
    """Render the adaptive budget versus the actual context size."""
    st.subheader("Adaptive context budget")
    columns = st.columns(4)
    columns[0].metric("Budget B(q)", _text(budget.get("budget_tokens"), "—"))
    columns[1].metric("Budget min", _text(budget.get("budget_min"), "—"))
    columns[2].metric("Budget max", _text(budget.get("budget_max"), "—"))
    columns[3].metric("Actual context", _text(context_tokens, "0"))

    st.plotly_chart(
        budget_vs_actual_figure(
            budget.get("budget_tokens") or 0, context_tokens or 0
        ),
        use_container_width=True,
    )
    if budget.get("reason"):
        st.caption("Budget rationale: {reason}".format(reason=str(budget.get("reason"))))
    if budget.get("adjustment") is not None:
        st.caption(
            "Budget adjustment f(q) = {value}".format(value=str(budget.get("adjustment")))
        )


def render_compression(compression: Mapping[str, Any]) -> None:
    """Render the conditional compression stage output."""
    st.subheader("Conditional extractive compression")
    st.caption(
        "Compression runs only when the selected context exceeds B(q). When the "
        "context already fits the budget, was_compressed is false and no sentences "
        "are removed."
    )
    columns = st.columns(4)
    columns[0].metric(
        "Compressed", "Yes" if compression.get("was_compressed") else "No"
    )
    columns[1].metric(
        "Original tokens", _text(compression.get("original_tokens"), "0")
    )
    columns[2].metric(
        "Compressed tokens", _text(compression.get("compressed_tokens"), "0")
    )
    columns[3].metric(
        "Compression ratio", _text(compression.get("compression_ratio"), "—")
    )

    counts = st.columns(2)
    counts[0].metric(
        "Retained sentences", _text(compression.get("retained_sentences"), "0")
    )
    counts[1].metric("Removed sentences", _text(compression.get("removed_count"), "0"))


def render(client: ACWMClient) -> None:
    """Render the pipeline inspection page for the last query."""
    render_page_header(
        "Pipeline inspection",
        "Trace the last query through retrieval, hybrid ranking, MMR selection, "
        "budget checks, compression and context assembly.",
    )

    health_result = client.health()
    if not health_result.ok:
        render_offline_banner(health_result)

    payload = st.session_state.get(LAST_QUERY_KEY)
    if not isinstance(payload, Mapping):
        st.info("Run a query on the Ask page first.")
        return

    question = payload.get("query")
    if question:
        st.markdown("**Question:** {question}".format(question=str(question)))

    analysis = _as_mapping(payload.get("query_analysis"))
    budget = _as_mapping(payload.get("budget_estimate"))
    candidates = _as_list(payload.get("candidates"))
    selected = ordered_selected(_as_list(payload.get("selected_passages")))
    compression = _as_mapping(payload.get("compression"))
    context_tokens = payload.get("context_tokens") or 0

    render_query_analysis(analysis)
    st.divider()

    render_budget(budget, context_tokens)
    st.divider()

    st.subheader("Hybrid relevance ranking")
    st.caption("{count} candidate passage(s) were scored.".format(count=len(candidates)))
    st.plotly_chart(relevance_breakdown_figure(candidates), use_container_width=True)
    st.divider()

    st.subheader("MMR diversity selection")
    st.caption("{count} passage(s) were selected.".format(count=len(selected)))
    st.plotly_chart(mmr_figure(selected), use_container_width=True)
    st.divider()

    render_compression(compression)
    st.divider()

    st.subheader("Final context passages (selection rank order)")
    st.caption(
        "Passages as returned by the backend, ordered by selection_rank. The "
        "assembled prompt itself is reordered into document order by the backend."
    )
    render_passages_table(selected)

    context_text = payload.get("context_text")
    with st.expander("Assembled context text", expanded=False):
        if context_text:
            st.text(str(context_text))
        else:
            st.caption("The backend returned no assembled context text for this query.")


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
