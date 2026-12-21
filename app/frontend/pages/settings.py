"""Settings page: session-scoped ACWM tuning parameters and validation."""

from __future__ import annotations

import math
import sys
from html import escape as _escape_html
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import ACWMClient, get_client  # noqa: E402
from app.frontend.components.layout import render_error, render_page_header  # noqa: E402
from app.frontend.components.status import (  # noqa: E402
    embedding_fallback_warning,
    render_offline_banner,
)
from app.frontend.components.validation import (  # noqa: E402
    LLM_PROVIDER_CHOICES,
    settings_payload,
    validate_settings,
)

_DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_SESSION_NOTICE = (
    "Settings changes are session-scoped: the backend keeps them in memory and "
    "resets them when it restarts."
)
_CHUNKING_NOTICE = (
    "Changing chunk_size, chunk_overlap or embedding_model requires re-uploading "
    "the documents so existing files are re-chunked and re-embedded."
)

#: Weight segment colours, matching the dashboard chart palette.
_WEIGHT_COLORS = (
    ("alpha", "α semantic", "#22D3EE"),
    ("beta", "β lexical", "#FBBF24"),
    ("gamma", "γ informativeness", "#A78BFA"),
)

#: Parameter guide cards: (icon, title, description, formula chip).
_GUIDE_CARDS = (
    (
        "⚖️",
        "Hybrid relevance weights",
        "Each candidate is scored by a convex combination of semantic similarity, "
        "lexical overlap and informativeness. alpha + beta + gamma must equal 1.0.",
        "S = α·Sim_sem + β·Lex + γ·Info",
    ),
    (
        "🧩",
        "MMR diversity selection",
        "Lambda balances relevance against redundancy. At 0.0 selection is purely "
        "relevance-driven; at 1.0 the redundancy penalty dominates.",
        "M = S − λ·max Sim(p, p′)",
    ),
    (
        "📏",
        "Adaptive context budget",
        "B(q) grows with query complexity and stays bounded between B_min and "
        "B_max. Over-provisioned retrieval fetches far more candidates than k ≫ B(q).",
        "B(q) = B_min + f(q)",
    ),
    (
        "✂️",
        "Chunking & retrieval pool",
        "Chunk overlap must be smaller than the chunk size. Changing chunking or "
        "the embedding model requires re-uploading documents to re-index them.",
        "CHUNK_SIZE=512 · CHUNK_OVERLAP=64",
    ),
)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    """Return *value* as a mapping, or an empty mapping."""
    return value if isinstance(value, Mapping) else {}


def _bounded_float(value: Any, default: float, minimum: float, maximum: float) -> float:
    """Return *value* clamped into ``[minimum, maximum]``, or *default*."""
    if value is None or isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return min(max(number, minimum), maximum)


def _bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    """Return *value* clamped into ``[minimum, maximum]``, or *default*."""
    if value is None or isinstance(value, bool):
        return default
    try:
        number = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(number, minimum), maximum)


def _current_budget(settings: Mapping[str, Any], name: str) -> Any:
    """Read a budget value that the backend may report under either alias."""
    if name in settings:
        return settings.get(name)
    alias = "budget_min" if name == "budget_min_tokens" else "budget_max"
    return settings.get(alias)


def _text(value: Any, fallback: str = "?") -> str:
    """Return *value* as display text."""
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


def _fmt(value: Any, fallback: str = "?") -> str:
    """Format a numeric value compactly (e.g. ``0.5``), else as plain text."""
    if value is None or isinstance(value, bool):
        return fallback
    try:
        number = float(value)
    except (TypeError, ValueError):
        return _text(value, fallback)
    if math.isnan(number) or math.isinf(number):
        return fallback
    return "{0:g}".format(number)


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


def _notice_cards_html() -> str:
    """Render the session-scope and re-chunking notices as two cards."""
    return (
        '<div class="acwm-notice-grid">'
        '<div class="acwm-notice-card">'
        '<span class="acwm-notice-icon" aria-hidden="true">💡</span>'
        "<div>"
        '<div class="acwm-notice-title">Session-scoped settings</div>'
        '<div class="acwm-notice-text">' + _escape_html(_SESSION_NOTICE) + "</div>"
        "</div></div>"
        '<div class="acwm-notice-card acwm-notice-warn">'
        '<span class="acwm-notice-icon" aria-hidden="true">⚠️</span>'
        "<div>"
        '<div class="acwm-notice-title">Re-chunking required</div>'
        '<div class="acwm-notice-text">' + _escape_html(_CHUNKING_NOTICE) + "</div>"
        "</div></div>"
        "</div>"
    )


def _form_section_html(icon: str, title: str, description: str) -> str:
    """Render a compact section header used inside the settings form."""
    return (
        '<div class="acwm-form-section">'
        '<span class="acwm-form-section-icon" aria-hidden="true">{icon}</span>'
        "<div>"
        '<div class="acwm-form-section-title">{title}</div>'
        '<div class="acwm-form-section-desc">{desc}</div>'
        "</div></div>"
    ).format(
        icon=_escape_html(icon),
        title=_escape_html(title),
        desc=_escape_html(description),
    )


def _snapshot_chips_html(
    settings: Mapping[str, Any],
    llm_available: Any,
) -> str:
    """Render the live backend configuration as a row of chips."""
    provider = _text(settings.get("llm_provider"), "unknown")
    available = bool(llm_available)
    chips: List[str] = [
        _chip(
            "🔌 LLM: {provider} · {state}".format(
                provider=provider,
                state="available" if available else "unavailable",
            ),
            "ok" if available else "warn",
        ),
        _chip(
            "🗄️ Vector store: {store}".format(
                store=_text(settings.get("vector_store_type"), "unknown")
            )
        ),
        _chip(
            "🧠 {model}".format(
                model=_text(settings.get("embedding_model"), _DEFAULT_EMBEDDING_MODEL)
            )
        ),
        _chip(
            "⚖️ Weights α/β/γ: {a} / {b} / {c}".format(
                a=_fmt(settings.get("alpha")),
                b=_fmt(settings.get("beta")),
                c=_fmt(settings.get("gamma")),
            )
        ),
        _chip("🧩 MMR λ: {value}".format(value=_fmt(settings.get("mmr_lambda")))),
        _chip(
            "📏 Budget: {low}–{high} tokens".format(
                low=_fmt(_current_budget(settings, "budget_min_tokens")),
                high=_fmt(_current_budget(settings, "budget_max_tokens")),
            )
        ),
        _chip(
            "✂️ Chunk {size} / overlap {overlap}".format(
                size=_fmt(settings.get("chunk_size")),
                overlap=_fmt(settings.get("chunk_overlap")),
            )
        ),
        _chip(
            "📚 Candidate pool: {pool}".format(
                pool=_fmt(settings.get("candidate_pool_size"))
            )
        ),
    ]
    return _chips_row(chips)


def _weight_bar_html(alpha: Any, beta: Any, gamma: Any) -> str:
    """Render a stacked live weight bar with a sum validity chip."""
    values: Dict[str, float] = {
        "alpha": _bounded_float(alpha, 0.0, 0.0, 1.0),
        "beta": _bounded_float(beta, 0.0, 0.0, 1.0),
        "gamma": _bounded_float(gamma, 0.0, 0.0, 1.0),
    }
    total = values["alpha"] + values["beta"] + values["gamma"]
    valid = abs(total - 1.0) <= 1e-6

    segments: List[str] = []
    legend: List[str] = []
    for key, label, color in _WEIGHT_COLORS:
        value = values[key]
        width = (value / total * 100.0) if total > 0 else 0.0
        segments.append(
            '<span class="acwm-weight-seg" style="width: {width:.2f}%; '
            'background: {color};" title="{label} {value:.3f}"></span>'.format(
                width=width, color=color, label=label, value=value
            )
        )
        legend.append(
            '<span class="acwm-weight-item">'
            '<i class="acwm-weight-dot" style="background: {color};"></i>'
            "{label} <strong>{value:.3f}</strong></span>".format(
                color=color, label=label, value=value
            )
        )

    if valid:
        status = _chip("✓ alpha + beta + gamma = 1.000", "ok")
    else:
        status = _chip(
            "⚠ sum = {total:.3f} — must equal 1.0".format(total=total),
            "bad",
        )

    return (
        '<div class="acwm-weight-panel">'
        '<div class="acwm-weight-head">'
        "<span>Weight balance</span>"
        + status
        + "</div>"
        '<div class="acwm-weight-bar">'
        + "".join(segments)
        + "</div>"
        '<div class="acwm-weight-legend">'
        + "".join(legend)
        + "</div></div>"
    )


def _lambda_bar_html(lambda_value: Any) -> str:
    """Render the MMR lambda position on a 0–1 relevance/diversity scale."""
    value = _bounded_float(lambda_value, 0.5, 0.0, 1.0)
    percent = value * 100.0
    return (
        '<div class="acwm-lambda-panel">'
        '<div class="acwm-weight-head">'
        "<span>MMR relevance ↔ diversity balance</span>"
        + _chip("λ = {value:.3f}".format(value=value))
        + "</div>"
        '<div class="acwm-lambda-track">'
        '<span class="acwm-lambda-marker" style="left: {pct:.2f}%;"></span>'
        "</div>"
        '<div class="acwm-lambda-ends">'
        "<span>0.0 · relevance-focused</span>"
        "<span>1.0 · diversity-focused</span>"
        "</div></div>"
    ).format(pct=percent)


def _budget_and_chunk_chips_html(
    budget_min: Any,
    budget_max: Any,
    chunk_size: Any,
    chunk_overlap: Any,
    pool_size: Any,
) -> str:
    """Render live consistency hints derived from the current form inputs."""
    low = _bounded_int(budget_min, 256, 1, 32768)
    high = _bounded_int(budget_max, 2048, 1, 65536)
    size = _bounded_int(chunk_size, 512, 1, 8192)
    overlap = _bounded_int(chunk_overlap, 64, 0, 8192)
    pool = _bounded_int(pool_size, 20, 1, 500)

    chips: List[str] = []
    if high < low:
        chips.append(
            _chip(
                "⚠ budget max ({high}) must be ≥ budget min ({low})".format(
                    high=high, low=low
                ),
                "bad",
            )
        )
    else:
        chips.append(
            _chip(
                "B(q) stays inside {low}–{high} tokens".format(low=low, high=high)
            )
        )

    if overlap >= size:
        chips.append(
            _chip(
                "⚠ overlap ({overlap}) must be smaller than chunk size ({size})".format(
                    overlap=overlap, size=size
                ),
                "bad",
            )
        )
    else:
        stride = size - overlap
        ratio = (float(overlap) / float(size)) * 100.0 if size > 0 else 0.0
        chips.append(
            _chip(
                "chunk stride {stride} tokens · overlap {ratio:.1f}%".format(
                    stride=stride, ratio=ratio
                )
            )
        )
    chips.append(
        _chip(
            "retrieve k = {pool} candidates before ranking".format(pool=pool)
        )
    )
    return _chips_row(chips)


def render_parameter_guide() -> None:
    """Render a collapsed, read-only guide to the ACWM parameters."""
    with st.expander("What do these parameters change?", expanded=False):
        cards: List[str] = []
        for icon, title, description, formula in _GUIDE_CARDS:
            cards.append(
                '<div class="acwm-stage-card">'
                '<div class="acwm-stage-head">'
                '<span class="acwm-stage-icon" aria-hidden="true">{icon}</span>'
                '<span class="acwm-stage-title">{title}</span>'
                "</div>"
                '<div class="acwm-stage-desc">{description}</div>'
                '<div class="acwm-stage-formula">{formula}</div>'
                "</div>".format(
                    icon=_escape_html(icon),
                    title=_escape_html(title),
                    description=_escape_html(description),
                    formula=_escape_html(formula),
                )
            )
        st.markdown(
            '<div class="acwm-stages">' + "".join(cards) + "</div>",
            unsafe_allow_html=True,
        )


def render_secrets() -> None:
    """Render masked, display-only provider key inputs (never submitted)."""
    with st.expander("Provider API keys (display only — never submitted)", expanded=False):
        st.caption(
            "These fields are masked and are NOT sent to the backend. The backend "
            "never returns or accepts secrets through /settings; OPENAI_API_KEY and "
            "GOOGLE_API_KEY are read from .env or the environment when the backend "
            "starts."
        )
        st.text_input(
            "OPENAI_API_KEY",
            value="",
            type="password",
            key="masked_openai_api_key",
            help="Display only. Set OPENAI_API_KEY in .env or the environment.",
        )
        st.text_input(
            "GOOGLE_API_KEY",
            value="",
            type="password",
            key="masked_google_api_key",
            help="Display only. Set GOOGLE_API_KEY in .env or the environment.",
        )


def render(client: ACWMClient) -> None:
    """Render the settings page."""
    render_page_header(
        "Settings",
        "Tune the ACWM weights, budgets, chunking and providers for this backend "
        "session.",
    )

    health_result = client.health()
    offline = not health_result.ok
    if offline:
        render_offline_banner(health_result)
    else:
        health = _as_mapping(health_result.data)
        warning = embedding_fallback_warning(health)
        if warning:
            st.warning(warning)

    settings_result = client.get_settings()
    if not settings_result.ok:
        if not offline:
            render_error(settings_result)
        else:
            st.info("Settings cannot be loaded while the backend is offline.")
        return

    settings = _as_mapping(settings_result.data)
    llm_available = settings.get("llm_available")

    st.markdown(_notice_cards_html(), unsafe_allow_html=True)

    st.caption("Current backend configuration (live)")
    st.markdown(
        _snapshot_chips_html(settings, llm_available), unsafe_allow_html=True
    )

    provider_value = str(settings.get("llm_provider") or "mock").strip()
    if provider_value in LLM_PROVIDER_CHOICES:
        provider_index = LLM_PROVIDER_CHOICES.index(provider_value)
    else:
        provider_index = 0
        st.caption(
            "The backend reports an unrecognised provider ({provider}); choose a "
            "supported one before saving.".format(provider=provider_value or "<empty>")
        )

    alpha_value = _bounded_float(settings.get("alpha"), 0.5, 0.0, 1.0)
    beta_value = _bounded_float(settings.get("beta"), 0.3, 0.0, 1.0)
    gamma_value = _bounded_float(settings.get("gamma"), 0.2, 0.0, 1.0)
    lambda_value = _bounded_float(settings.get("mmr_lambda"), 0.5, 0.0, 1.0)
    budget_min_value = _bounded_int(
        _current_budget(settings, "budget_min_tokens"), 256, 1, 32768
    )
    budget_max_value = _bounded_int(
        _current_budget(settings, "budget_max_tokens"), 2048, 1, 65536
    )
    chunk_size_value = _bounded_int(settings.get("chunk_size"), 512, 1, 8192)
    chunk_overlap_value = _bounded_int(settings.get("chunk_overlap"), 64, 0, 8192)
    pool_value = _bounded_int(settings.get("candidate_pool_size"), 20, 1, 500)
    embedding_value = str(
        settings.get("embedding_model") or _DEFAULT_EMBEDDING_MODEL
    )

    with st.form("acwm_settings_form"):
        st.markdown(
            _form_section_html(
                "⚖️",
                "Hybrid relevance weights",
                "S(p, q) = α·Sim_sem + β·Lex + γ·Info — alpha + beta + gamma "
                "must equal 1.0.",
            ),
            unsafe_allow_html=True,
        )
        weight_columns = st.columns(3)
        alpha = weight_columns[0].number_input(
            "alpha (semantic)",
            min_value=0.0,
            max_value=1.0,
            value=alpha_value,
            step=0.05,
            format="%.3f",
        )
        beta = weight_columns[1].number_input(
            "beta (lexical)",
            min_value=0.0,
            max_value=1.0,
            value=beta_value,
            step=0.05,
            format="%.3f",
        )
        gamma = weight_columns[2].number_input(
            "gamma (informativeness)",
            min_value=0.0,
            max_value=1.0,
            value=gamma_value,
            step=0.05,
            format="%.3f",
        )
        st.markdown(_weight_bar_html(alpha, beta, gamma), unsafe_allow_html=True)

        st.markdown(
            _form_section_html(
                "🧩",
                "Selection and budget",
                "M = S − λ·max Sim(p, p′) balances redundancy; B(q) = B_min + f(q) "
                "is bounded by the configured minimum and maximum.",
            ),
            unsafe_allow_html=True,
        )
        selection_columns = st.columns(3)
        mmr_lambda = selection_columns[0].number_input(
            "MMR lambda",
            min_value=0.0,
            max_value=1.0,
            value=lambda_value,
            step=0.05,
            format="%.3f",
        )
        budget_min_tokens = selection_columns[1].number_input(
            "Budget min (tokens)",
            min_value=1,
            max_value=32768,
            value=budget_min_value,
            step=16,
        )
        budget_max_tokens = selection_columns[2].number_input(
            "Budget max (tokens)",
            min_value=1,
            max_value=65536,
            value=budget_max_value,
            step=16,
        )
        st.markdown(_lambda_bar_html(mmr_lambda), unsafe_allow_html=True)

        st.markdown(
            _form_section_html(
                "✂️",
                "Chunking & retrieval pool",
                "Chunk overlap must be smaller than the chunk size. The candidate "
                "pool is retrieved before hybrid ranking and MMR selection.",
            ),
            unsafe_allow_html=True,
        )
        chunk_columns = st.columns(3)
        chunk_size = chunk_columns[0].number_input(
            "Chunk size (tokens)",
            min_value=1,
            max_value=8192,
            value=chunk_size_value,
            step=16,
        )
        chunk_overlap = chunk_columns[1].number_input(
            "Chunk overlap (tokens)",
            min_value=0,
            max_value=8192,
            value=chunk_overlap_value,
            step=8,
        )
        candidate_pool_size = chunk_columns[2].number_input(
            "Candidate pool size",
            min_value=1,
            max_value=500,
            value=pool_value,
            step=1,
        )

        st.markdown(
            _form_section_html(
                "🔌",
                "Providers",
                "Choose the pluggable LLM provider and the sentence-embedding model "
                "used for indexing and retrieval.",
            ),
            unsafe_allow_html=True,
        )
        provider_columns = st.columns(2)
        llm_provider = provider_columns[0].selectbox(
            "LLM provider",
            list(LLM_PROVIDER_CHOICES),
            index=provider_index,
        )
        embedding_model = provider_columns[1].text_input(
            "Embedding model",
            value=embedding_value,
        )

        st.markdown(
            _budget_and_chunk_chips_html(
                budget_min_tokens,
                budget_max_tokens,
                chunk_size,
                chunk_overlap,
                candidate_pool_size,
            ),
            unsafe_allow_html=True,
        )
        submitted = st.form_submit_button("💾 Save settings", type="primary")

    render_parameter_guide()
    render_secrets()

    if not submitted:
        return

    values: Dict[str, Any] = {
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "mmr_lambda": float(mmr_lambda),
        "budget_min_tokens": int(budget_min_tokens),
        "budget_max_tokens": int(budget_max_tokens),
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(chunk_overlap),
        "candidate_pool_size": int(candidate_pool_size),
        "llm_provider": str(llm_provider),
        "embedding_model": str(embedding_model),
    }

    errors: List[str] = validate_settings(values)
    if errors:
        st.error("Settings were not sent to the backend. Fix the following:")
        for error in errors:
            st.error(error)
        return

    with st.spinner("Applying settings…"):
        result = client.update_settings(settings_payload(values))

    if not result.ok:
        render_error(result)
        return

    st.success("Settings updated for this backend session.")
    payload = _as_mapping(result.data)
    updated = payload.get("updated")
    if isinstance(updated, Mapping) and updated:
        st.caption("Values applied by the backend:")
        st.dataframe(
            [
                {"Field": str(field), "Value": str(value)}
                for field, value in updated.items()
            ],
            hide_index=True,
        )
    else:
        st.caption("The backend confirmed the update but reported no changed fields.")


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
