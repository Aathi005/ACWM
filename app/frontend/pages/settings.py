"""Settings page: session-scoped ACWM tuning parameters and validation."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import ACWMClient, get_client  # noqa: E402
from app.frontend.components.layout import render_error, render_page_header  # noqa: E402
from app.frontend.components.status import render_offline_banner  # noqa: E402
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

    settings_result = client.get_settings()
    if not settings_result.ok:
        if not offline:
            render_error(settings_result)
        else:
            st.info("Settings cannot be loaded while the backend is offline.")
        return

    settings = _as_mapping(settings_result.data)
    llm_available = settings.get("llm_available")

    st.info(_SESSION_NOTICE)
    st.info(_CHUNKING_NOTICE)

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
        st.markdown("**Hybrid relevance weights** (alpha + beta + gamma must equal 1.0)")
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
        st.caption(
            "alpha + beta + gamma = {total:.3f}".format(
                total=float(alpha) + float(beta) + float(gamma)
            )
        )

        st.markdown("**Selection and budget**")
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

        st.markdown("**Chunking**")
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

        st.markdown("**Providers**")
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

        submitted = st.form_submit_button("Save settings", type="primary")

    metrics = st.columns(2)
    metrics[0].metric(
        "LLM available", "Yes" if llm_available else "No"
    )
    metrics[1].metric("Vector store", str(settings.get("vector_store_type") or "?"))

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
