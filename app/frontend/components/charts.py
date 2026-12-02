"""Plotly figure builders for the ACWM dashboard.

Every builder is defensive: empty or malformed input yields an annotation-only
figure (or skips missing values) instead of an exception.  Missing scores are
plotted as gaps, never as fabricated zeros, except for stage latencies where
the contract treats an absent interval as ``0.0``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import plotly.graph_objects as go

#: Human labels for the eight backend timing keys.
STAGE_LABELS: Mapping[str, str] = {
    "query_analysis": "1. Query analysis",
    "adaptive_context_budget": "2. Adaptive context budget",
    "over_provisioned_retrieval": "3. Over-provisioned retrieval",
    "hybrid_relevance_ranking": "4. Hybrid relevance ranking",
    "mmr_diversity_selection": "5. MMR diversity selection",
    "budget_check": "6. Budget check",
    "conditional_extractive_compression": "7. Conditional compression",
    "context_assembly_generation": "8. Context assembly & generation",
}

#: Stage keys in pipeline execution order.
ACWM_STAGES: List[str] = [
    "query_analysis",
    "adaptive_context_budget",
    "over_provisioned_retrieval",
    "hybrid_relevance_ranking",
    "mmr_diversity_selection",
    "budget_check",
    "conditional_extractive_compression",
    "context_assembly_generation",
]

_LAYOUT_DEFAULTS: Dict[str, Any] = {
    "template": "plotly_white",
    "margin": dict(l=10, r=10, t=50, b=10),
}


def _as_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    """Return *value* as a float, else *default* (never raises)."""
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _short_label(value: Any, fallback: str, limit: int = 26) -> str:
    """Return a compact axis label for *value*."""
    text = str(value or "").strip()
    if not text:
        return fallback
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def empty_figure(message: str) -> Any:
    """Return an annotation-only figure carrying *message*."""
    try:
        figure = go.Figure()
        figure.add_annotation(
            text=str(message or "Nothing to display."),
            showarrow=False,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            font=dict(size=14, color="#666666"),
        )
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
        figure.update_layout(height=260, **dict(_LAYOUT_DEFAULTS))
        return figure
    except Exception:  # noqa: BLE001 - last-resort fallback
        return go.Figure()


def budget_vs_actual_figure(budget_tokens: int, context_tokens: int) -> Any:
    """Grouped bars comparing the adaptive budget with the actual context."""
    try:
        budget = _as_float(budget_tokens, 0.0) or 0.0
        actual = _as_float(context_tokens, 0.0) or 0.0
        figure = go.Figure(
            data=[
                go.Bar(
                    name="Adaptive budget B(q)",
                    x=["Context window"],
                    y=[budget],
                    marker_color="#4C78A8",
                ),
                go.Bar(
                    name="Actual context tokens",
                    x=["Context window"],
                    y=[actual],
                    marker_color="#F58518",
                ),
            ]
        )
        figure.update_layout(
            barmode="group",
            title="Budget vs actual context tokens",
            yaxis_title="Tokens",
            height=340,
            **dict(_LAYOUT_DEFAULTS),
        )
        return figure
    except Exception:  # noqa: BLE001
        return empty_figure("Budget versus actual context could not be plotted.")


def relevance_breakdown_figure(candidates: Sequence[Mapping[str, Any]]) -> Any:
    """Grouped bars for the three hybrid-relevance components per candidate."""
    try:
        rows = [row for row in (candidates or []) if isinstance(row, Mapping)]
        if not rows:
            return empty_figure("No candidate passages were returned for this query.")

        labels: List[str] = []
        for index, row in enumerate(rows, 1):
            source = row.get("doc_filename") or row.get("chunk_id") or ""
            labels.append(
                "{index}. {name}".format(
                    index=index, name=_short_label(source, "passage")
                )
            )

        # These are the raw components Sim_sem, Lex and Info; the weights
        # (alpha/beta/gamma) are applied by the backend, not re-applied here.
        series: Tuple[Tuple[str, str], ...] = (
            ("Sim_sem", "semantic_score"),
            ("Lex", "lexical_score"),
            ("Info", "informativeness"),
        )
        traces = [
            go.Bar(
                name=name,
                x=labels,
                y=[_as_float(row.get(key)) for row in rows],
            )
            for name, key in series
        ]
        figure = go.Figure(data=traces)
        figure.update_layout(
            barmode="group",
            title="Hybrid relevance components per candidate",
            xaxis_title="Candidate passage",
            yaxis_title="Score (missing values are gaps)",
            height=380,
            **dict(_LAYOUT_DEFAULTS),
        )
        return figure
    except Exception:  # noqa: BLE001
        return empty_figure("Candidate relevance scores could not be plotted.")


def mmr_figure(selected: Sequence[Mapping[str, Any]]) -> Any:
    """Bars for the MMR score and redundancy penalty of selected passages."""
    try:
        rows = [row for row in (selected or []) if isinstance(row, Mapping)]
        if not rows:
            return empty_figure("No passages were selected by MMR for this query.")

        labels: List[str] = []
        for index, row in enumerate(rows, 1):
            rank = row.get("selection_rank")
            source = row.get("doc_filename") or row.get("chunk_id") or ""
            labels.append(
                "{rank}. {name}".format(
                    rank=rank if rank is not None else index,
                    name=_short_label(source, "passage"),
                )
            )

        figure = go.Figure(
            data=[
                go.Bar(
                    name="MMR score M(p)",
                    x=labels,
                    y=[_as_float(row.get("mmr_score")) for row in rows],
                ),
                go.Bar(
                    name="Redundancy penalty",
                    x=labels,
                    y=[_as_float(row.get("redundancy_penalty")) for row in rows],
                ),
            ]
        )
        figure.update_layout(
            barmode="group",
            title="MMR score versus redundancy penalty",
            xaxis_title="Selected passage",
            yaxis_title="Score (missing values are gaps)",
            height=380,
            **dict(_LAYOUT_DEFAULTS),
        )
        return figure
    except Exception:  # noqa: BLE001
        return empty_figure("MMR scores could not be plotted.")


def stage_latency_figure(timing: Mapping[str, Any]) -> Any:
    """Horizontal bars of per-stage latency in milliseconds, in stage order."""
    timings: Mapping[str, Any] = timing if isinstance(timing, Mapping) else {}
    try:
        labels: List[str] = []
        values: List[float] = []
        for key in ACWM_STAGES:
            labels.append(STAGE_LABELS.get(key, key))
            value = _as_float(timings.get(key), 0.0)
            values.append(value if value is not None else 0.0)

        figure = go.Figure(
            data=[
                go.Bar(
                    name="Stage latency",
                    x=values,
                    y=labels,
                    orientation="h",
                    marker_color="#54A24B",
                )
            ]
        )
        figure.update_layout(
            title="Per-stage latency (milliseconds)",
            xaxis_title="Milliseconds",
            yaxis=dict(autorange="reversed"),
            height=380,
            **dict(_LAYOUT_DEFAULTS),
        )
        return figure
    except Exception:  # noqa: BLE001
        return empty_figure("Stage latencies could not be plotted.")
