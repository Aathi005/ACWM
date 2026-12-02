"""Shared page layout helpers (headers, errors, notices, stage flow)."""

from __future__ import annotations

from typing import List, Tuple

import streamlit as st

from app.frontend.client import APIResult, format_validation_detail

#: Badge shown when the backend answered with its mock provider.
MOCK_BADGE_TEXT = "Mock Response"

#: (stage title, plain-text description) for the eight ACWM stages.
_STAGE_FLOW: Tuple[Tuple[str, str], ...] = (
    (
        "Query analysis",
        "Classify the question as factual, comparative, multi-hop, summarization "
        "or multi-section and estimate how much evidence it needs.",
    ),
    (
        "Adaptive context budget",
        "Compute B(q) = B_min + f(q), bounded by the configured minimum and maximum.",
    ),
    (
        "Over-provisioned retrieval",
        "Fetch a candidate pool much larger than the budget (CANDIDATE_POOL_SIZE, "
        "default 20).",
    ),
    (
        "Hybrid relevance ranking",
        "Score each candidate with S = α·Sim_sem + β·Lex + γ·Info, where α + β + γ = 1.",
    ),
    (
        "MMR diversity selection",
        "Greedily select passages with M = S − λ·max Sim(p, p'), balancing relevance "
        "and redundancy.",
    ),
    (
        "Budget check",
        "Keep adding passages until the selected context reaches B(q).",
    ),
    (
        "Conditional extractive compression",
        "Compress only when the selected context exceeds B(q); if it already fits, "
        "compression is skipped.",
    ),
    (
        "Context assembly & generation",
        "Reorder retained passages into document order, assemble the prompt and call "
        "the configured LLM provider.",
    ),
)


def render_page_header(title: str, description: str) -> None:
    """Render a consistent page header."""
    st.title(title)
    if description:
        st.caption(description)
    st.divider()


def render_error(result: APIResult) -> None:
    """Render a friendly error with optional technical details (no tracebacks)."""
    if result is None:
        st.error("The backend request did not complete.")
        return

    st.error(result.error_text())

    technical: List[str] = []
    if result.status_code is not None:
        technical.append("HTTP status: {code}".format(code=result.status_code))
    detail_text = format_validation_detail(result.detail)
    if detail_text:
        technical.append("Backend detail: {detail}".format(detail=detail_text))
    elif result.detail is not None:
        technical.append("Backend detail: {detail}".format(detail=str(result.detail)))
    if result.is_connection_error:
        technical.append("The request never reached the backend.")

    if technical:
        with st.expander("Technical details"):
            for line in technical:
                st.write(line)


def render_mock_badge(is_mock: bool) -> None:
    """Render a prominent badge when the answer came from the mock provider."""
    if not is_mock:
        return
    st.warning(
        "**{badge}** — the backend used the deterministic mock provider, so this "
        "text is a placeholder, not a model-generated answer. Do not treat it as "
        "evidence.".format(badge=MOCK_BADGE_TEXT)
    )


def render_stage_flow() -> None:
    """Render the eight ACWM stages with their paper formulas in plain text."""
    st.markdown("**ACWM pipeline (8 stages)**")
    for index, (title, detail) in enumerate(_STAGE_FLOW, 1):
        st.markdown(
            "{index}. **{title}** — {detail}".format(
                index=index,
                title=title,
                detail=detail,
            )
        )


def render_method_notice(method: str) -> None:
    """Explain that only ACWM is wired up in Phase 5."""
    if method == "acwm":
        return
    st.warning(
        "Only ACWM is wired in Phase 5. The backend currently executes the ACWM "
        "pipeline regardless of the selected method ({method}); baseline methods "
        "land in Phase 6.".format(method=method)
    )
