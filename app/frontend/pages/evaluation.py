"""Evaluation page: dataset configuration, guardrails and recorded results."""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import ACWMClient, get_client  # noqa: E402
from app.frontend.components.layout import render_page_header  # noqa: E402
from app.frontend.components.status import render_offline_banner  # noqa: E402

#: Flip only once the evaluation harness has produced recorded results.
MEASURED_RESULTS_AVAILABLE = False


def render(client: ACWMClient) -> None:
    """Render the evaluation page."""
    render_page_header(
        "Evaluation",
        "How the ACWM harness measures baselines on QASPER, and where reproducible "
        "results are stored.",
    )

    health_result = client.health()
    if not health_result.ok:
        render_offline_banner(health_result)

    st.subheader("Benchmark dataset: QASPER")
    st.markdown(
        "- Documents are chunked at **512 tokens** with **64 tokens of overlap**.\n"
        "- Queries are drawn from the QASPER dev split by default.\n"
        "- The same chunking configuration is used for every baseline so the "
        "comparison stays fair."
    )

    st.subheader("Guardrails")
    st.warning(
        "Never download the full QASPER dataset without owner approval. Build and "
        "verify the harness against small local fixtures first, then scale up "
        "deliberately."
    )
    st.markdown(
        "- Reproducibility artefacts (configuration snapshots, per-query records "
        "and aggregate metrics) belong in `experiments/results/`.\n"
        "- Every reported number must come from a recorded run; this dashboard "
        "never estimates or invents scores."
    )

    st.subheader("What the harness will report")
    st.markdown(
        "Per method: answer relevance, faithfulness, evidence coverage, Recall@5, "
        "context tokens, latency (ms) and token reduction (%)."
    )

    st.subheader("Measured results")
    if not MEASURED_RESULTS_AVAILABLE:
        st.info("No measured evaluation results yet — the harness lands in Phase 6.")
    else:
        st.info(
            "Measured results are available; open the Baselines page to run and "
            "review a benchmark."
        )


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
