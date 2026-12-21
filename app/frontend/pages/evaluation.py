"""Evaluation page: dataset, baselines, metrics and reproducibility.

The live benchmark form and results live on the Baselines page; this page
documents how the comparison is produced so the two pages do not duplicate the
same runner.  Nothing on this page reports a score unless it came from a live
measurement on the Baselines page.
"""

from __future__ import annotations

import sys
from html import escape as _escape_html
from pathlib import Path
from typing import Any, List, Mapping, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import ACWMClient, get_client  # noqa: E402
from app.frontend.components.layout import (  # noqa: E402
    render_page_header,
    render_page_link,
)
from app.frontend.components.status import render_offline_banner  # noqa: E402

#: ``False`` means no pre-recorded measurement artefacts are shipped with the
#: repository.  The live benchmark on the Baselines page is an on-demand call.
MEASURED_RESULTS_AVAILABLE = False

#: Evaluation workflow steps: (icon, title, description).
_EVAL_STEPS: Tuple[Tuple[str, str, str], ...] = (
    (
        "📥",
        "Fix the corpus",
        "Every method receives the same documents, chunks, embeddings and LLM "
        "provider, so the only difference is the method itself.",
    ),
    (
        "❓",
        "Load queries",
        "Questions come from the QASPER dev split by default, or from the "
        "deterministic built-in fixture for offline verification.",
    ),
    (
        "▶️",
        "Run every method",
        "ACWM and all four baselines execute live on the same questions and "
        "corpus chunks.",
    ),
    (
        "📊",
        "Measure and report",
        "The backend records only measured metrics; anything the provider cannot "
        "measure is returned as null and omitted from the dashboard.",
    ),
)

#: Dataset and chunking cards: (icon, title, body, tag).
_SETUP_CARDS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "🗂️",
        "Dataset",
        "Queries come from the QASPER dev split by default. The built-in local "
        "fixture keeps the harness verifiable offline without downloading the "
        "full dataset.",
        "QASPER dev split · local fixture available",
    ),
    (
        "✂️",
        "Chunking",
        "Documents are chunked at 512 tokens with 64 tokens of overlap. Every "
        "method uses the same chunks, embeddings and LLM provider, so only the "
        "method itself differs.",
        "CHUNK_SIZE=512 · CHUNK_OVERLAP=64",
    ),
)

#: Baseline descriptions: (icon, label, description).
_BASELINE_CARDS: Tuple[Tuple[str, str, str], ...] = (
    (
        "🤖",
        "ACWM",
        "The full eight-stage pipeline: adaptive budget, over-provisioned "
        "retrieval, hybrid ranking, MMR selection and conditional compression.",
    ),
    (
        "📚",
        "Fixed top-k",
        "Dense retrieval of the top 5 passages with no hybrid re-ranking, MMR, "
        "adaptive budget or compression.",
    ),
    (
        "🗂️",
        "Full context",
        "Sends the entire indexed corpus to the LLM in the prompt without "
        "selection or budgeting.",
    ),
    (
        "⚖️",
        "Re-ranked",
        "Retrieves a candidate pool, applies hybrid relevance ranking and keeps "
        "the top 5 passages.",
    ),
    (
        "✂️",
        "Fixed compression",
        "Hybrid top-10 passages compressed at a fixed 512-token budget.",
    ),
)

#: Metric descriptions: (icon, name, description, optional formula tag).
_METRIC_CARDS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "🎯",
        "Answer relevance",
        "How well the generated answer addresses the asked question. Needs a "
        "non-mock LLM judge.",
        "judge metric",
    ),
    (
        "🔗",
        "Faithfulness",
        "Whether the answer is supported by the retrieved context. Needs a "
        "non-mock LLM judge.",
        "judge metric",
    ),
    (
        "📚",
        "Evidence coverage",
        "Share of the gold evidence passages represented in the selected "
        "context.",
        "",
    ),
    (
        "🔍",
        "Recall@5",
        "Whether relevant chunks appear in the top 5 retrieved passages.",
        "recall@5",
    ),
    (
        "🪙",
        "Context tokens",
        "Tokens actually sent to the LLM after budgeting and compression.",
        "tokens",
    ),
    (
        "⏱️",
        "Latency (ms)",
        "Wall-clock time for the method's own work, measured per query.",
        "milliseconds",
    ),
    (
        "📉",
        "Token reduction (%)",
        "Reduction relative to the fixed-context baseline, measured by the "
        "backend.",
        "(T_base − T_ACWM) / T_base × 100",
    ),
)

#: Reproducibility cards: (icon, title, body, tag).
_REPRO_CARDS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "📝",
        "Recorded runs only",
        "Every reported number comes from a recorded run; nothing is estimated "
        "or filled in later.",
        "no estimates",
    ),
    (
        "💾",
        "Explicit artefacts",
        "JSON/CSV artefacts (configuration snapshot, per-query rows, aggregates) "
        "are written only when the harness runs with an explicit output_dir, "
        "for example experiments/results/.",
        "output_dir required",
    ),
    (
        "🧪",
        "Read-only dashboard",
        "The dashboard never writes result files: the benchmark API runs with "
        "output_dir=None.",
        "output_dir=None",
    ),
    (
        "🌱",
        "Recorded provenance",
        "The benchmark request carries a seed, provider, embedding model and "
        "corpus counts so each run is traceable.",
        "seed recorded",
    ),
)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    """Return *value* as a mapping, or an empty mapping."""
    return value if isinstance(value, Mapping) else {}


def _text(value: Any, fallback: str = "?") -> str:
    """Return *value* as display text."""
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


def _chip(label: str, variant: str = "") -> str:
    """Return a styled chip span; *label* is escaped."""
    classes = "acwm-chip" + (" acwm-chip-" + variant if variant else "")
    return '<span class="{cls}">{label}</span>'.format(
        cls=classes, label=_escape_html(str(label))
    )


def _overview_chips_html(health: Mapping[str, Any], online: bool) -> str:
    """Render the evaluation status strip derived from the health payload."""
    chips: List[str] = []
    if online and health:
        chips.append(
            _chip(
                "📄 Corpus: {docs} document(s) · {chunks} chunk(s)".format(
                    docs=_text(health.get("documents_indexed"), "0"),
                    chunks=_text(health.get("total_chunks"), "0"),
                )
            )
        )
        chips.append(
            _chip(
                "🧠 Embeddings: {model}".format(
                    model=_text(health.get("embedding_model"), "unknown")
                )
            )
        )
        chips.append(
            _chip(
                "🔌 LLM: {provider} · {state}".format(
                    provider=_text(health.get("llm_provider"), "unknown"),
                    state="available"
                    if health.get("llm_available")
                    else "unavailable",
                ),
                "ok" if health.get("llm_available") else "warn",
            )
        )
    else:
        chips.append(_chip("🔌 Backend offline", "warn"))
    chips.append(
        _chip(
            "🧪 No pre-recorded results shipped" if not MEASURED_RESULTS_AVAILABLE
            else "🧪 Recorded artefacts available",
            "warn" if not MEASURED_RESULTS_AVAILABLE else "ok",
        )
    )
    return '<div class="acwm-chip-row">' + "".join(chips) + "</div>"


def _callout_html(
    icon: str,
    title: str,
    text: str,
) -> str:
    """Render a highlighted honesty callout."""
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


def _step_cards_html() -> str:
    """Render the evaluation workflow as numbered stage cards."""
    cards: List[str] = []
    for index, (icon, title, description) in enumerate(_EVAL_STEPS, 1):
        cards.append(
            '<div class="acwm-stage-card">'
            '<div class="acwm-stage-head">'
            '<span class="acwm-stage-num">{index:02d}</span>'
            '<span class="acwm-stage-icon" aria-hidden="true">{icon}</span>'
            '<span class="acwm-stage-title">{title}</span>'
            "</div>"
            '<div class="acwm-stage-desc">{description}</div>'
            "</div>".format(
                index=index,
                icon=_escape_html(icon),
                title=_escape_html(title),
                description=_escape_html(description),
            )
        )
    return '<div class="acwm-stages">' + "".join(cards) + "</div>"


def _card_html(icon: str, title: str, body: str, tag: str = "") -> str:
    """Render one evaluation info card."""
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
    """Render a responsive grid of evaluation cards."""
    return (
        '<div class="acwm-eval-grid">'
        + "".join(_card_html(*card) for card in cards)
        + "</div>"
    )


def render(client: ACWMClient) -> None:
    """Render the evaluation methodology page."""
    render_page_header(
        "Evaluation",
        "How ACWM and the baselines are compared: dataset, metrics and "
        "reproducibility.",
    )

    health_result = client.health()
    online = bool(health_result.ok)
    health = _as_mapping(health_result.data) if online else {}
    if not online:
        render_offline_banner(health_result)

    st.caption("Evaluation at a glance")
    st.markdown(_overview_chips_html(health, online), unsafe_allow_html=True)

    if MEASURED_RESULTS_AVAILABLE:
        status_text = (
            "Pre-recorded measurement artefacts are available in this workspace. "
            "Numbers shown by the dashboard still come only from measured runs."
        )
    else:
        status_text = (
            "No pre-recorded measurements are shipped with this repository. This "
            "page documents the methodology; measured results appear only after a "
            "live benchmark run on the Baselines page."
        )
    st.markdown(
        _callout_html("📢", "Honest reporting status", status_text),
        unsafe_allow_html=True,
    )

    st.subheader("Evaluation workflow")
    st.caption("From shared corpus to measured metrics in four steps.")
    st.markdown(_step_cards_html(), unsafe_allow_html=True)

    st.subheader("Dataset and chunking")
    st.markdown(_cards_grid_html(_SETUP_CARDS), unsafe_allow_html=True)
    st.caption(
        "Full QASPER downloads require owner approval; the built-in local fixture "
        "keeps the harness verifiable offline."
    )

    st.subheader("Baselines compared")
    st.caption(
        "All five methods execute live on the same corpus and questions; the "
        "Baselines page runs them head-to-head."
    )
    baseline_cards = tuple(
        (icon, label, description, "baseline" if label != "ACWM" else "full pipeline")
        for icon, label, description in _BASELINE_CARDS
    )
    st.markdown(_cards_grid_html(baseline_cards), unsafe_allow_html=True)

    st.subheader("Metrics")
    st.caption(
        "Answer relevance and faithfulness need a non-mock judge; when a metric "
        "is unavailable the backend returns null and the dashboard omits it "
        "instead of showing a placeholder."
    )
    st.markdown(_cards_grid_html(_METRIC_CARDS), unsafe_allow_html=True)

    st.subheader("Reproducibility")
    st.caption(
        "Every reported number comes from a recorded run; nothing is estimated."
    )
    st.markdown(_cards_grid_html(_REPRO_CARDS), unsafe_allow_html=True)

    st.subheader("Run a benchmark")
    st.markdown(
        _callout_html(
            "🚀",
            "Run the live comparison",
            "The live comparison runs on the same corpus as your questions. "
            "Without indexed documents, tick 'Use built-in fixture' on the "
            "Baselines page.",
        ),
        unsafe_allow_html=True,
    )
    render_page_link("pages/baselines.py", "Open Baselines & benchmarks", "📈")


if __name__ == "__main__":
    _client = get_client()
    try:
        render(_client)
    finally:
        _client.close()
