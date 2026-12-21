"""About page: the ACWM concept and the eight-stage pipeline in brief.

A static explanatory page that stays honest about what ACWM is and how its
results are measured.  It reads the backend health only to surface the
standard offline banner; it never reports or invents benchmark numbers.
"""

from __future__ import annotations

import sys
from html import escape as _escape_html
from pathlib import Path
from typing import List, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import ACWMClient, get_client  # noqa: E402
from app.frontend.components.layout import (  # noqa: E402
    render_page_header,
    render_page_link,
    render_stage_flow,
)
from app.frontend.components.status import render_offline_banner  # noqa: E402

#: Concept cards: (icon, title, body, tag).
_CONCEPT_CARDS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "🧩",
        "The problem",
        "Standard RAG either takes a fixed top-k or sends the whole corpus. "
        "Both ignore how much context the question actually needs, wasting "
        "tokens and adding noise that can hide the right evidence.",
        "fixed context is blunt",
    ),
    (
        "📐",
        "The idea",
        "Adaptive Context Window Management treats the context window as a "
        "budget. It estimates the query's information need, retrieves a larger "
        "candidate pool, then selects and compresses only the evidence that "
        "fits that budget.",
        "budget-aware context",
    ),
    (
        "🧭",
        "The goal",
        "Deliver a compact, relevant and diverse set of passages in original "
        "document order, so the LLM answers from evidence rather than filler.",
        "relevant · diverse · grounded",
    ),
)

#: Design pillars: (icon, title, body, tag).
_PRINCIPLE_CARDS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "🎯",
        "Query-aware budget",
        "Query type and complexity shape f(q), so the budget "
        "B(q) = B_min + f(q) adapts per question while staying between the "
        "configured minimum and maximum token bounds.",
        "B(q) = B_min + f(q)",
    ),
    (
        "📚",
        "Retrieve wide, keep narrow",
        "Over-provisioned retrieval fetches a candidate pool much larger than "
        "the final context. Retrieval is deliberately generous; selection "
        "decides what actually reaches the prompt.",
        "candidate pool > final context",
    ),
    (
        "⚖️",
        "Relevance plus diversity",
        "Hybrid scoring blends semantic similarity, lexical overlap and "
        "informativeness, with weights summing to 1. MMR then penalises "
        "redundancy so complementary passages survive.",
        "S = α·Sim_sem + β·Lex + γ·Info · M = S − λ·max Sim(p, p′)",
    ),
    (
        "✂️",
        "Compress only if needed",
        "If the selected passages already fit B(q), compression is skipped. "
        "Only an over-budget context is trimmed with query-guided extractive "
        "compression, after which retained passages are reordered back into "
        "document order for the prompt.",
        "conditional compression · document-order assembly",
    ),
)


def _card_html(icon: str, title: str, body: str, tag: str = "") -> str:
    """Render one explanatory card using the evaluation-page card styles."""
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


def _cards_grid_html(cards: Sequence[Tuple[str, str, str, str]]) -> str:
    """Render a responsive grid of explanatory cards."""
    return (
        '<div class="acwm-eval-grid">'
        + "".join(_card_html(*card) for card in cards)
        + "</div>"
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


def render(client: ACWMClient) -> None:
    """Render the About ACWM page."""
    render_page_header(
        "About ACWM",
        "Adaptive Context Window Management — the concept behind it and how "
        "the eight-stage pipeline works.",
    )

    health_result = client.health()
    if not health_result.ok:
        render_offline_banner(health_result)

    st.markdown(
        _callout_html(
            "💡",
            "ACWM in one sentence",
            "Adaptive Context Window Management (ACWM) decides how much "
            "context a question needs, retrieves more candidates than it plans "
            "to keep, selects a relevant and non-redundant subset, and "
            "compresses only when that subset still exceeds the query-specific "
            "budget.",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(_cards_grid_html(_CONCEPT_CARDS), unsafe_allow_html=True)

    st.subheader("How it works — the eight stages")
    render_stage_flow()

    st.subheader("Design principles")
    st.caption(
        "Why the pipeline is shaped this way rather than as a fixed top-k "
        "lookup."
    )
    st.markdown(_cards_grid_html(_PRINCIPLE_CARDS), unsafe_allow_html=True)

    st.markdown(
        _callout_html(
            "📢",
            "Measured, not hardcoded",
            "The dashboard ships no pre-recorded results. Every score shown on "
            "the Baselines page comes from a live benchmark run on your corpus "
            "and chosen provider, and is clearly labelled when the mock "
            "provider or fallback embeddings are in use. The Evaluation page "
            "documents the dataset, baselines, metrics and reproducibility "
            "rules.",
        ),
        unsafe_allow_html=True,
    )

    columns = st.columns(3)
    with columns[0]:
        render_page_link("pages/ask.py", "Ask a question", "💬")
    with columns[1]:
        render_page_link("pages/baselines.py", "Run a benchmark", "📈")
    with columns[2]:
        render_page_link("pages/evaluation.py", "Evaluation methodology", "🧪")


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
