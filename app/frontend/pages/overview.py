"""Overview page: backend health, active settings and the ACWM pipeline."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import ACWMClient, get_client  # noqa: E402
from app.frontend.components.layout import (  # noqa: E402
    render_error,
    render_page_header,
    render_stage_flow,
)
from app.frontend.components.status import (  # noqa: E402
    embedding_fallback_warning,
    render_offline_banner,
)


def _printable(value: Any, fallback: str = "?") -> str:
    """Return *value* as display text, falling back for missing values."""
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


def _yes_no(value: Any) -> str:
    """Return ``Yes``/``No`` for a boolean-ish backend flag."""
    if value is None:
        return "unknown"
    return "Yes" if bool(value) else "No"


def render_health_summary(health: Mapping[str, Any]) -> None:
    """Render the ``GET /health`` payload as metrics."""
    if not isinstance(health, Mapping):
        st.info("The backend returned no health information.")
        return

    st.subheader("Backend health")
    top = st.columns(3)
    top[0].metric("Status", _printable(health.get("status"), "unknown"))
    top[1].metric("Version", _printable(health.get("version")))
    top[2].metric("Vector store", _printable(health.get("vector_store")))

    middle = st.columns(3)
    middle[0].metric("Documents indexed", _printable(health.get("documents_indexed"), "0"))
    middle[1].metric("Chunks indexed", _printable(health.get("total_chunks"), "0"))
    middle[2].metric("Embedding model", _printable(health.get("embedding_model")))

    bottom = st.columns(2)
    bottom[0].metric("LLM provider", _printable(health.get("llm_provider")))
    bottom[1].metric("LLM available", _yes_no(health.get("llm_available")))

    st.caption(
        "Source: GET /health. These values are reported by the backend; they are "
        "not measured or estimated by the dashboard."
    )


def render_settings_summary(settings: Mapping[str, Any]) -> None:
    """Render the ``GET /settings`` payload as metrics."""
    if not isinstance(settings, Mapping):
        st.info("The backend returned no settings information.")
        return

    st.subheader("Active settings")
    weights = st.columns(4)
    weights[0].metric("alpha", _printable(settings.get("alpha")))
    weights[1].metric("beta", _printable(settings.get("beta")))
    weights[2].metric("gamma", _printable(settings.get("gamma")))
    weights[3].metric("MMR lambda", _printable(settings.get("mmr_lambda")))

    budgets = st.columns(4)
    budgets[0].metric("Budget min (tokens)", _printable(settings.get("budget_min")))
    budgets[1].metric("Budget max (tokens)", _printable(settings.get("budget_max")))
    budgets[2].metric("Chunk size", _printable(settings.get("chunk_size")))
    budgets[3].metric("Chunk overlap", _printable(settings.get("chunk_overlap")))

    model = st.columns(2)
    model[0].metric("LLM provider", _printable(settings.get("llm_provider")))
    model[1].metric("Embedding model", _printable(settings.get("embedding_model")))

    st.caption(
        "Source: GET /settings. Settings are session-scoped in backend memory and "
        "reset when the backend restarts."
    )


def render(client: ACWMClient) -> None:
    """Render the project overview page."""
    render_page_header(
        "ACWM overview",
        "Adaptive Context Window Management — inspect backend health, active "
        "settings and the eight-stage pipeline.",
    )

    health_result = client.health()
    offline = not health_result.ok
    if offline:
        render_offline_banner(health_result)
    else:
        health = health_result.data if isinstance(health_result.data, Mapping) else {}
        warning = embedding_fallback_warning(health)
        if warning:
            st.warning(warning)
        render_health_summary(health)

    settings_result = client.get_settings()
    if settings_result.ok:
        settings = settings_result.data if isinstance(settings_result.data, Mapping) else {}
        render_settings_summary(settings)
    elif not offline:
        st.subheader("Active settings")
        render_error(settings_result)
    else:
        st.caption("Settings are unavailable while the backend is offline.")

    st.divider()
    with st.expander("How ACWM works (8 stages)", expanded=False):
        render_stage_flow()


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
