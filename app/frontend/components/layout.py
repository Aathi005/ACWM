"""Shared page layout helpers (headers, errors, notices, stage flow)."""

from __future__ import annotations

import math
from html import escape
from typing import Any, Dict, List, Mapping, Optional, Tuple

import streamlit as st

from app.frontend.client import APIResult, format_validation_detail
from app.frontend.components.charts import METHOD_LABELS

#: Badge shown when the backend answered with its mock provider.
MOCK_BADGE_TEXT = "Mock Response"

#: Methods the Phase-6 backend executes live (all five).
SUPPORTED_METHODS: Tuple[str, ...] = (
    "acwm",
    "fixed_topk",
    "full_context",
    "reranked",
    "fixed_compression",
)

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

#: Short symbol/formula chip shown under each stage description.
_STAGE_FORMULAS: Tuple[str, ...] = (
    "5 query types",
    "B(q) = B_min + f(q)",
    "k = 20 candidates",
    "S = α·Sim_sem + β·Lex + γ·Info",
    "M = S − λ·max Sim(p, p′)",
    "|C| ≥ B(q)",
    "compress only if |C| > B(q)",
    "document order → prompt → LLM",
)


def _alias_value(
    settings: Mapping[str, Any], primary: str, alias: str
) -> Any:
    """Return ``settings[primary]``, falling back to ``settings[alias]``."""
    value = settings.get(primary)
    if value is None:
        value = settings.get(alias)
    return value


def _compact_number(value: Any) -> Optional[str]:
    """Return *value* as a compact decimal (``0.5``), or ``None`` if unusable."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    text = "{0:.3f}".format(number)
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _compact_integer(value: Any) -> Optional[str]:
    """Return *value* as a compact integer string, or ``None`` if unusable."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return str(int(round(number)))


def stage_formulas(settings: Optional[Mapping[str, Any]] = None) -> List[str]:
    """Return the eight stage chips, bound to *settings* when available.

    A live value is only substituted when the backend actually reported it;
    anything missing keeps the paper's static formula instead of inventing a
    number.
    """
    formulas: List[str] = list(_STAGE_FORMULAS)
    if not isinstance(settings, Mapping):
        return formulas

    budget_min = _compact_integer(
        _alias_value(settings, "budget_min_tokens", "budget_min")
    )
    budget_max = _compact_integer(
        _alias_value(settings, "budget_max_tokens", "budget_max")
    )
    if budget_min is not None and budget_max is not None:
        formulas[1] = "{low}–{high} tokens".format(low=budget_min, high=budget_max)

    pool = _compact_integer(settings.get("candidate_pool_size"))
    if pool is not None:
        formulas[2] = "k = {pool}".format(pool=pool)

    alpha = _compact_number(settings.get("alpha"))
    beta = _compact_number(settings.get("beta"))
    gamma = _compact_number(settings.get("gamma"))
    if alpha is not None and beta is not None and gamma is not None:
        formulas[3] = "{alpha}·Sim_sem + {beta}·Lex + {gamma}·Info".format(
            alpha=alpha, beta=beta, gamma=gamma
        )

    lam = _compact_number(settings.get("mmr_lambda"))
    if lam is not None:
        formulas[4] = "λ = {lam}".format(lam=lam)

    return formulas


def render_page_header(title: str, description: str) -> None:
    """Render a consistent page header."""
    st.title(title)
    if description:
        st.caption(description)
    st.divider()


def render_page_link(page: str, label: str, icon: str = "") -> None:
    """Render an in-app navigation link.

    ``st.page_link`` is only valid inside a multipage run; when a page script
    is executed on its own the call is replaced by a plain caption so the page
    still renders.
    """
    try:
        st.page_link(page, label=label, icon=icon)
    except Exception:  # noqa: BLE001 - navigation is cosmetic, never fatal
        st.caption(label)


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


def render_stage_flow(settings: Optional[Mapping[str, Any]] = None) -> None:
    """Render the eight ACWM stages as a responsive card flow.

    *settings* (the ``GET /settings`` payload) binds the active budget range,
    candidate pool size, hybrid weights and MMR lambda into the relevant
    cards.  When it is missing or incomplete the paper's static formulas are
    shown instead, so a value is never invented.
    """
    st.caption("Pipeline stages 01–08, from question to grounded answer.")
    formulas = stage_formulas(settings)
    cards: List[str] = []
    for index, ((title, detail), formula) in enumerate(
        zip(_STAGE_FLOW, formulas), 1
    ):
        cards.append(
            '<div class="acwm-stage-card">'
            '<div class="acwm-stage-head">'
            '<span class="acwm-stage-num">{index:02d}</span>'
            '<span class="acwm-stage-title">{title}</span>'
            "</div>"
            '<div class="acwm-stage-desc">{detail}</div>'
            '<div class="acwm-stage-formula">{formula}</div>'
            "</div>".format(
                index=index,
                title=escape(title),
                detail=escape(detail),
                formula=escape(formula),
            )
        )
    st.markdown(
        '<div class="acwm-stage-flow">' + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )


def render_method_notice(method: str) -> None:
    """Warn only when *method* is not one the backend can execute.

    All five methods (ACWM plus the four baselines) execute live in Phase 6, so
    selecting a baseline is no longer a warning.  The symbol is kept for
    compatibility with callers written against the Phase-5 helper.
    """
    key = str(method or "").strip().lower()
    if key in SUPPORTED_METHODS:
        return
    st.warning(
        "Unknown method '{method}'. The backend supports: {supported}. Pick one "
        "of these in the Method selector.".format(
            method=str(method), supported=", ".join(SUPPORTED_METHODS)
        )
    )


def method_stage_flags(
    metadata: Mapping[str, Any],
    method: str,
) -> Dict[str, bool]:
    """Return which ACWM stages the executed *method* actually uses.

    The backend reports these explicitly in ``metadata`` for baselines.  For
    ACWM (and for payloads that predate the flags) the full pipeline is assumed
    only when the method is ACWM or unknown/blank; arbitrary method strings do
    not silently inherit ACWM behaviour.
    """
    data: Mapping[str, Any] = metadata if isinstance(metadata, Mapping) else {}
    key = str(method or "").strip().lower()
    is_acwm = key in ("", "acwm")

    def flag(name: str) -> bool:
        value = data.get(name)
        if isinstance(value, bool):
            return value
        return is_acwm

    return {
        "uses_adaptive_budget": flag("method_uses_adaptive_budget"),
        "uses_mmr": flag("method_uses_mmr"),
        "uses_hybrid_ranking": flag("method_uses_hybrid_ranking"),
        "uses_compression": flag("method_uses_compression"),
        "query_analysis_display_only": bool(
            data.get("query_analysis_display_only", False)
        ),
    }


# ── Method display labels and live specs ───────────────────────────
#: Full, research-grade display label for every executable method.
METHOD_DISPLAY_LABELS: Mapping[str, str] = {
    "acwm": "ACWM · Adaptive Budget + Hybrid + MMR + Compression",
    "fixed_topk": "Fixed Top-k · Dense Retrieval Baseline",
    "full_context": "Full Context · No Retrieval (Upper-Bound Baseline)",
    "reranked": "Reranked · Dense + Hybrid Re-scoring",
    "fixed_compression": "Fixed Compression · Static Budget Baseline",
}

#: One-line honest description per method (no emojis, no claimed numbers).
METHOD_DESCRIPTIONS: Mapping[str, str] = {
    "acwm": (
        "Full 8-stage pipeline: adaptive budget, hybrid ranking, MMR diversity "
        "selection and conditional extractive compression."
    ),
    "fixed_topk": (
        "Dense top-5 retrieval with no hybrid re-ranking, MMR, budget or "
        "compression."
    ),
    "full_context": (
        "Sends the entire indexed corpus to the LLM without retrieval, "
        "selection or compression."
    ),
    "reranked": (
        "Candidate pool scored with hybrid ranking; keeps the top 5 passages "
        "with no MMR, adaptive budget or compression."
    ),
    "fixed_compression": (
        "Hybrid top-10 passages compressed to a fixed 512-token budget that is "
        "not adapted to the query."
    ),
}

#: ``FIXED_TOPK`` in ``app/baselines/fixed_topk.py`` (mirrored, never imported:
#: the frontend only ever talks to the backend over HTTP).
BASELINE_FIXED_TOP_K = 5

#: ``FIXED_TOPK`` in ``app/baselines/reranked.py``.
BASELINE_RERANKED_TOP_K = 5

#: ``FIXED_COMPRESSION_TOP_K`` in ``app/baselines/fixed_compression.py``.
BASELINE_FIXED_COMPRESSION_TOP_K = 10

#: ``FIXED_COMPRESSION_BUDGET_TOKENS`` in ``app/baselines/fixed_compression.py``.
BASELINE_FIXED_COMPRESSION_BUDGET_TOKENS = 512

#: Documented paper defaults, used only when /settings did not report a value.
_PAPER_BUDGET_MIN = 256
_PAPER_BUDGET_MAX = 2048
_PAPER_CANDIDATE_POOL = 20
_PAPER_ALPHA = 0.5
_PAPER_BETA = 0.3
_PAPER_GAMMA = 0.2
_PAPER_MMR_LAMBDA = 0.5


def method_display_label(method: str) -> str:
    """Return the full display label for *method* (never empty)."""
    key = str(method or "").strip().lower()
    label = METHOD_DISPLAY_LABELS.get(key)
    if label:
        return label
    # Fall back to the compact chart label, then to the raw backend key.
    chart_label = METHOD_LABELS.get(key)
    if chart_label:
        return str(chart_label)
    raw = str(method or "").strip()
    return raw or "not reported by the backend"


def _spec_integer(
    settings: Mapping[str, Any],
    primary: str,
    alias: str,
    default: int,
) -> str:
    """Return a compact integer from *settings*, else the documented default."""
    compact = _compact_integer(_alias_value(settings, primary, alias))
    if compact is not None:
        return compact
    return str(default)


def _spec_number(
    settings: Mapping[str, Any],
    key: str,
    default: float,
) -> str:
    """Return a compact decimal from *settings*, else the documented default."""
    compact = _compact_number(settings.get(key))
    if compact is not None:
        return compact
    return _compact_number(default) or str(default)


def method_spec(
    method: str,
    settings: Optional[Mapping[str, Any]] = None,
    health: Optional[Mapping[str, Any]] = None,
) -> str:
    """Return a one-line live spec for *method* (never invents a number).

    Every reported value comes from the ``GET /settings`` / ``GET /health``
    payloads.  When a value is missing the documented paper default is shown
    instead (B_min=256, B_max=2048, k=20, α/β/γ=0.5/0.3/0.2, λ=0.5) because
    those defaults are part of the locked contract, not a measurement.
    """
    key = str(method or "").strip().lower()
    settings_data: Mapping[str, Any] = settings if isinstance(settings, Mapping) else {}
    health_data: Mapping[str, Any] = health if isinstance(health, Mapping) else {}

    budget_min = _spec_integer(
        settings_data, "budget_min_tokens", "budget_min", _PAPER_BUDGET_MIN
    )
    budget_max = _spec_integer(
        settings_data, "budget_max_tokens", "budget_max", _PAPER_BUDGET_MAX
    )
    pool = _spec_integer(
        settings_data, "candidate_pool_size", "candidate_pool_size", _PAPER_CANDIDATE_POOL
    )
    alpha = _spec_number(settings_data, "alpha", _PAPER_ALPHA)
    beta = _spec_number(settings_data, "beta", _PAPER_BETA)
    gamma = _spec_number(settings_data, "gamma", _PAPER_GAMMA)
    lam = _spec_number(settings_data, "mmr_lambda", _PAPER_MMR_LAMBDA)

    if key == "acwm":
        parts: List[str] = [
            "B(q) ∈ [{low}, {high}]".format(low=budget_min, high=budget_max),
            "k = {pool}".format(pool=pool),
            "α={alpha} / β={beta} / γ={gamma}".format(
                alpha=alpha, beta=beta, gamma=gamma
            ),
            "λ={lam}".format(lam=lam),
        ]
        model = str(health_data.get("llm_model") or "").strip()
        if model:
            parts.append(model)
        return " · ".join(parts)

    if key == "reranked":
        return (
            "candidate pool k = {pool} · α / β / γ = {alpha} / {beta} / {gamma} · "
            "keep top {top}".format(
                pool=pool,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                top=BASELINE_RERANKED_TOP_K,
            )
        )

    if key == "fixed_compression":
        return (
            "candidate pool k = {pool} · α / β / γ = {alpha} / {beta} / {gamma} · "
            "keep top {top} · compress to {budget} tok (fixed, not B(q))".format(
                pool=pool,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                top=BASELINE_FIXED_COMPRESSION_TOP_K,
                budget=BASELINE_FIXED_COMPRESSION_BUDGET_TOKENS,
            )
        )

    if key == "fixed_topk":
        return (
            "dense top-{top} retrieval (direct) · no hybrid re-ranking / MMR / "
            "budget / compression".format(top=BASELINE_FIXED_TOP_K)
        )

    if key == "full_context":
        parts = ["entire indexed corpus"]
        tokens = _compact_integer(health_data.get("total_indexed_tokens"))
        if tokens is not None:
            parts.append("{count:,} tokens".format(count=int(tokens)))
        parts.append("no retrieval / MMR / budget / compression")
        return " · ".join(parts)

    return ""
