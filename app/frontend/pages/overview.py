"""Overview page: system health, active settings and the ACWM pipeline."""

from __future__ import annotations

import json
import math
import sys
from html import escape
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import ACWMClient, APIResult, get_client  # noqa: E402
from app.frontend.components.layout import (  # noqa: E402
    render_error,
    render_page_header,
    render_stage_flow,
)
from app.frontend.components.status import (  # noqa: E402
    embedding_fallback_warning,
    render_offline_banner,
    vector_store_identity,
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


def _coerce_float(value: Any) -> Optional[float]:
    """Return *value* as a finite ``float``, or ``None`` when unusable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _int_text(value: Any, fallback: str = "0") -> str:
    """Return a whole-number telemetry value (``0`` when empty)."""
    number = _coerce_float(value)
    if number is None:
        return fallback
    return str(int(round(number)))


def _avg_chunk_text(value: Any) -> str:
    """Return the mean chunk size in tokens, or ``—`` when nothing is indexed."""
    number = _coerce_float(value)
    if number is None or number <= 0:
        return "—"
    return "{0:.1f}".format(number)


def _format_index_size(value: Any) -> str:
    """Format ``index_size_mb`` cleanly: ``0 KB``, ``16.5 KB`` or ``0.02 MB``."""
    number = _coerce_float(value)
    if number is None or number <= 0:
        return "0 KB"
    if number < 1.0:
        return "{0:.1f} KB".format(number * 1024.0)
    return "{0:.2f} MB".format(number)


def _format_ms(value: Any) -> str:
    """Return a latency in milliseconds, or ``—`` when not measured yet."""
    number = _coerce_float(value)
    if number is None:
        return "—"
    return "{0:.2f} ms".format(number)


def _format_percent(value: Any) -> str:
    """Return a 0–100 percentage with one decimal, or ``—`` when unmeasured."""
    number = _coerce_float(value)
    if number is None:
        return "—"
    return "{0:.1f}%".format(number)


def _run_count(value: Any) -> int:
    """Return the pipeline run count as a non-negative ``int``."""
    number = _coerce_float(value)
    if number is None or number <= 0:
        return 0
    return int(round(number))


def _range_text(settings: Mapping[str, Any]) -> str:
    """Return the configured budget range as ``min–max`` tokens."""
    minimum = _printable(
        settings.get("budget_min_tokens", settings.get("budget_min")), "?"
    )
    maximum = _printable(
        settings.get("budget_max_tokens", settings.get("budget_max")), "?"
    )
    return "{low}–{high}".format(low=minimum, high=maximum)


def _telemetry_card(label: str, value: str, meta: str = "") -> str:
    """Return one telemetry card; all fields are escaped."""
    meta_html = ""
    if meta:
        meta_html = '<div class="acwm-telemetry-meta">{meta}</div>'.format(
            meta=escape(meta)
        )
    return (
        '<div class="acwm-telemetry-card">'
        '<div class="acwm-telemetry-label">{label}</div>'
        '<div class="acwm-telemetry-value">{value}</div>'
        "{meta_html}"
        "</div>"
    ).format(
        label=escape(label),
        value=escape(value),
        meta_html=meta_html,
    )


def _health_http_label(health: Mapping[str, Any], result: Optional[APIResult]) -> str:
    """Return the HTTP status label measured on the ``/health`` request."""
    code = getattr(result, "status_code", None)
    if code == 200:
        return "200 OK"
    if code is not None:
        return "HTTP {code}".format(code=code)
    return _printable(health.get("status"), "unknown")


def _health_meta(health: Mapping[str, Any], result: Optional[APIResult]) -> str:
    """Return version, reported status and round-trip time for ``/health``."""
    parts = []
    version = str(health.get("version") or "").strip()
    if version:
        parts.append("v{version}".format(version=version))
    parts.append(_printable(health.get("status"), "unknown"))
    elapsed = getattr(result, "elapsed_ms", None)
    if isinstance(elapsed, (int, float)):
        parts.append("{elapsed:.1f} ms roundtrip".format(elapsed=float(elapsed)))
    return " · ".join(parts)


def _llm_model(health: Mapping[str, Any]) -> str:
    """Return the exact configured LLM model identifier when reported."""
    model = str(health.get("llm_model") or "").strip()
    if model:
        return model
    provider = str(health.get("llm_provider") or "").strip()
    return provider or "unknown"


def _llm_meta(health: Mapping[str, Any]) -> str:
    """Return provider and availability for the LLM telemetry card."""
    return "provider {provider} · available {available}".format(
        provider=_printable(health.get("llm_provider")),
        available=_yes_no(health.get("llm_available")),
    )


def _vector_store_value(health: Mapping[str, Any]) -> str:
    """Return ``STORE · IndexType`` (or the best available identity)."""
    identity = vector_store_identity(health)
    if identity:
        index = str(health.get("vector_store_index") or "").strip()
        metric = str(health.get("vector_store_metric") or "").strip()
        if index and metric:
            # Keep type + metric separated so the metric can live in the meta line.
            return "{store} · {index}".format(
                store=str(health.get("vector_store") or "").strip().upper(),
                index=index,
            )
        return identity
    return _printable(health.get("vector_store"))


def _vector_store_meta(health: Mapping[str, Any]) -> str:
    """Return the configured distance metric (or a neutral fallback)."""
    metric = str(health.get("vector_store_metric") or "").strip()
    if metric:
        return "distance metric: {metric}".format(metric=metric)
    return "vector store"


def render_health_summary(
    health: Mapping[str, Any],
    result: Optional[APIResult] = None,
) -> None:
    """Render the ``GET /health`` payload as exact system telemetry."""
    if not isinstance(health, Mapping):
        st.info("The backend returned no health information.")
        return

    st.subheader("System health")
    cards = [
        _telemetry_card(
            "GET /health",
            _health_http_label(health, result),
            _health_meta(health, result),
        ),
        _telemetry_card(
            "LLM model",
            _llm_model(health),
            _llm_meta(health),
        ),
        _telemetry_card(
            "Vector store",
            _vector_store_value(health),
            _vector_store_meta(health),
        ),
        _telemetry_card(
            "Embedding model",
            _printable(health.get("embedding_model")),
            "embedding fallback: {state}".format(
                state=_yes_no(health.get("embedding_fallback"))
            ),
        ),
        _telemetry_card(
            "Documents",
            _printable(health.get("documents_indexed"), "0"),
            "indexed in the active store",
        ),
        _telemetry_card(
            "Chunks",
            _printable(health.get("total_chunks"), "0"),
            "total chunks retrievable",
        ),
        _telemetry_card(
            "Embedding dim",
            _printable(health.get("embedding_dim"), "—"),
            "vector width of the active model",
        ),
        _telemetry_card(
            "Indexed tokens",
            _int_text(health.get("total_indexed_tokens"), "0"),
            "tokens across the active corpus",
        ),
        _telemetry_card(
            "Avg chunk tokens",
            _avg_chunk_text(health.get("avg_chunk_tokens")),
            "mean tokens per indexed chunk",
        ),
        _telemetry_card(
            "Index size",
            _format_index_size(health.get("index_size_mb")),
            "flat-index footprint (in memory)",
        ),
    ]
    st.markdown(
        '<div class="acwm-telemetry">' + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )


def render_pipeline_telemetry(health: Mapping[str, Any]) -> None:
    """Render the live pipeline telemetry strip from the ``/health`` payload.

    A cold backend (``pipeline_runs <= 0``) or a missing measurement renders
    ``—`` and a visible ``0 runs`` caption instead of a fabricated number.
    """
    if not isinstance(health, Mapping):
        st.info("No pipeline telemetry is available yet.")
        return

    runs = _run_count(health.get("pipeline_runs"))
    cold = runs <= 0

    def measured(value: Any, formatter: Any) -> str:
        if cold:
            return "—"
        return formatter(value)

    st.subheader("Pipeline Telemetry")
    cards = [
        _telemetry_card(
            "Avg retrieval latency",
            measured(health.get("avg_retrieval_latency_ms"), _format_ms),
            "mean per ACWM query",
        ),
        _telemetry_card(
            "Compression trigger rate",
            measured(health.get("compression_trigger_rate"), _format_percent),
            "queries where |C| > B(q)",
        ),
        _telemetry_card(
            "Mean budget utilization",
            measured(health.get("mean_budget_utilization"), _format_percent),
            "selected context vs. B(q)",
        ),
        _telemetry_card(
            "Pipeline runs",
            "{0} runs".format(runs),
            "recorded in this backend session",
        ),
    ]
    st.markdown(
        '<div class="acwm-telemetry">' + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )
    if cold:
        st.caption("0 runs · awaiting the first ACWM query.")
    else:
        st.caption(
            "{0} runs · rolling averages over this backend session.".format(runs)
        )


def _budget_setting(settings: Mapping[str, Any], primary: str, alias: str) -> Any:
    """Return ``settings[primary]``, falling back to the legacy *alias* key."""
    value = settings.get(primary)
    if value is None:
        value = settings.get(alias)
    return value


def config_snapshot(
    settings: Mapping[str, Any],
    health: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Return the exact active configuration snapshot used for provenance.

    Every value is read from the backend payloads; nothing is defaulted or
    invented.  ``llm_model`` is only included when ``/health`` reported one.
    """
    snapshot: Dict[str, Any] = {}
    if not isinstance(settings, Mapping):
        return snapshot

    health_data: Mapping[str, Any] = health if isinstance(health, Mapping) else {}

    snapshot["alpha"] = settings.get("alpha")
    snapshot["beta"] = settings.get("beta")
    snapshot["gamma"] = settings.get("gamma")
    snapshot["mmr_lambda"] = settings.get("mmr_lambda")
    snapshot["budget_min_tokens"] = _budget_setting(
        settings, "budget_min_tokens", "budget_min"
    )
    snapshot["budget_max_tokens"] = _budget_setting(
        settings, "budget_max_tokens", "budget_max"
    )
    snapshot["candidate_pool_size"] = settings.get("candidate_pool_size")
    snapshot["chunk_size"] = settings.get("chunk_size")
    snapshot["chunk_overlap"] = settings.get("chunk_overlap")
    snapshot["embedding_model"] = settings.get("embedding_model")

    provider = settings.get("llm_provider")
    if provider is None:
        provider = health_data.get("llm_provider")
    snapshot["llm_provider"] = provider

    model = health_data.get("llm_model")
    if model is not None and str(model).strip():
        snapshot["llm_model"] = str(model).strip()

    return snapshot


def config_json_text(
    settings: Mapping[str, Any],
    health: Optional[Mapping[str, Any]] = None,
) -> str:
    """Return the provenance snapshot as indented JSON text."""
    return json.dumps(config_snapshot(settings, health), indent=2)


def render_config_provenance(
    settings: Mapping[str, Any],
    health: Optional[Mapping[str, Any]] = None,
) -> None:
    """Render the ephemeral-config badge plus the copyable JSON snapshot."""
    if not isinstance(settings, Mapping):
        return

    st.markdown(
        '<div class="acwm-config-badge">'
        '<span class="acwm-config-dot"></span>'
        "Config State: Ephemeral (In-Memory)"
        "</div>",
        unsafe_allow_html=True,
    )
    with st.expander("Copy Config JSON", expanded=False):
        st.code(config_json_text(settings, health), language="json")


def render_settings_summary(
    settings: Mapping[str, Any],
    health: Optional[Mapping[str, Any]] = None,
) -> None:
    """Render the four settings that change results, not the whole settings page."""
    if not isinstance(settings, Mapping):
        st.info("The backend returned no settings information.")
        return

    st.subheader("Active settings")
    columns = st.columns(4)
    columns[0].metric(
        "Weights α / β / γ",
        "{alpha} / {beta} / {gamma}".format(
            alpha=_printable(settings.get("alpha")),
            beta=_printable(settings.get("beta")),
            gamma=_printable(settings.get("gamma")),
        ),
    )
    columns[1].metric("MMR λ", _printable(settings.get("mmr_lambda")))
    columns[2].metric("Budget (tokens)", _range_text(settings))
    columns[3].metric(
        "Chunk size / overlap",
        "{size} / {overlap}".format(
            size=_printable(settings.get("chunk_size")),
            overlap=_printable(settings.get("chunk_overlap")),
        ),
    )
    render_config_provenance(settings, health)


def render(client: ACWMClient) -> None:
    """Render the project overview page."""
    render_page_header(
        "Overview",
        "System health, live pipeline telemetry, active context settings and "
        "the eight-stage ACWM pipeline.",
    )

    health: Mapping[str, Any] = {}
    health_result = client.health()
    offline = not health_result.ok
    if offline:
        render_offline_banner(health_result)
    else:
        health = health_result.data if isinstance(health_result.data, Mapping) else {}
        warning = embedding_fallback_warning(health)
        if warning:
            st.warning(warning)
        render_health_summary(health, health_result)
        render_pipeline_telemetry(health)

    settings_data: Optional[Mapping[str, Any]] = None
    settings_result = client.get_settings()
    if settings_result.ok:
        settings = (
            settings_result.data if isinstance(settings_result.data, Mapping) else {}
        )
        settings_data = settings
        render_settings_summary(settings, health)
    elif not offline:
        render_error(settings_result)
    else:
        st.caption("Settings are unavailable while the backend is offline.")

    st.divider()
    st.subheader("How ACWM works — eight stages")
    st.caption(
        "Chips show the active configuration reported by /settings; stages "
        "without a reported value keep their paper formula."
    )
    render_stage_flow(settings_data)


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
