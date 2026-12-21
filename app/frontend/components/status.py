"""Backend status / connectivity widgets for the ACWM dashboard."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import streamlit as st

from app.frontend.client import ACWMClient, APIResult

#: Shown whenever the backend is running on deterministic fallback embeddings.
EMBEDDING_FALLBACK_WARNING = (
    "The backend is using deterministic fallback embeddings. Semantic relevance "
    "scores are placeholders until sentence-transformers is installed, so treat "
    "semantic rankings, MMR redundancy and evidence ordering as provisional."
)


def embedding_fallback_warning(health: Mapping[str, Any]) -> Optional[str]:
    """Return the fallback warning when *health* reports fallback embeddings."""
    if not isinstance(health, Mapping):
        return None
    if health.get("embedding_fallback"):
        return EMBEDDING_FALLBACK_WARNING
    return None


def backend_connection_error(result: APIResult) -> Optional[str]:
    """Return a friendly message when *result* is a connection failure."""
    if result is None or not getattr(result, "is_connection_error", False):
        return None
    message = result.error_text()
    if message:
        return message
    return (
        "Cannot reach the ACWM backend. Start it with: python run.py backend"
    )


def vector_store_identity(health: Mapping[str, Any]) -> str:
    """Return the exact vector-store identity, e.g. ``FAISS · IndexFlatIP (Cosine)``."""
    if not isinstance(health, Mapping):
        return ""
    store = str(health.get("vector_store") or "").strip()
    if not store:
        return ""
    label = store.upper()
    index = str(health.get("vector_store_index") or "").strip()
    metric = str(health.get("vector_store_metric") or "").strip()
    if index:
        label = "{store} · {index}".format(store=label, index=index)
    if metric:
        label = "{label} ({metric})".format(
            label=label, metric=metric[:1].upper() + metric[1:]
        )
    return label


def render_backend_status(client: ACWMClient) -> Optional[Dict[str, Any]]:
    """Render a compact backend status block and return the health payload.

    Returns ``None`` when the backend cannot be reached; an error box is shown
    instead of raising so every page can keep rendering.
    """
    try:
        result = client.health()
    except Exception:  # noqa: BLE001 - widgets must never crash the page
        st.error(
            "Cannot reach the ACWM backend. Start it with: python run.py backend"
        )
        return None

    if not result.ok:
        message = backend_connection_error(result) or result.error_text()
        st.error(message)
        return None

    health = result.data if isinstance(result.data, Mapping) else {}
    status = str(health.get("status") or "unknown")
    if status.lower() == "healthy":
        st.success("Backend online")
    else:
        st.warning("Backend reachable (status: {status})".format(status=status))

    warning = embedding_fallback_warning(health)
    if warning:
        st.warning(warning)

    return dict(health)


def render_offline_banner(result: APIResult) -> None:
    """Render a banner when *result* is a connection failure; otherwise no-op."""
    if result is None or result.ok:
        return
    message = backend_connection_error(result)
    if message:
        st.warning(message)
    elif not result.ok:
        st.warning(result.error_text())
