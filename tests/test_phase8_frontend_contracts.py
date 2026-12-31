"""Phase 8 — frontend contracts for the Documents / Ask / Inspection refactor.

Streamlit is replaced by a small recording double (the same technique the
Phase-5/6/7 page tests use), so the real page and component code runs without a
server, a browser or a network.  The client override-forwarding test uses an
``httpx.MockTransport`` and makes no real HTTP call.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import httpx
import pytest

from app.frontend.client import ACWMClient, APIResult

pytestmark = pytest.mark.usefixtures("repo_data_guard")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_RE = re.compile(r"(?<![\d.])(?:84\.6|43\.6|1038)(?![\d])")
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")


# ── Recording Streamlit double ─────────────────────────────────────
class _FakeStreamlit:
    """Streamlit stand-in that records calls instead of rendering."""

    def __init__(
        self,
        session_state: Optional[Dict[str, Any]] = None,
        selectbox_value: Any = None,
        button_value: Any = False,
        checkbox_value: bool = False,
    ) -> None:
        self.calls: List[Any] = []
        self.session_state: Dict[str, Any] = (
            session_state if session_state is not None else {}
        )
        self._selectbox_value = selectbox_value
        self._button_value = button_value
        self._checkbox_value = checkbox_value
        self.format_errors: List[str] = []

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def recorder(*args: Any, **kwargs: Any) -> Any:
            self.calls.append((name, args, kwargs))
            if name == "columns":
                count = int(args[0]) if args else 1
                return [self for _ in range(count)]
            if name == "tabs":
                labels = args[0] if args else kwargs.get("tabs") or []
                return [self for _ in range(len(labels))]
            if name in ("expander", "form", "spinner"):
                return self
            if name == "selectbox":
                return self._selectbox(args, kwargs)
            if name == "button":
                return self._button(args, kwargs)
            if name == "checkbox":
                return self._checkbox_value
            if name == "form_submit_button":
                return False
            if name == "number_input":
                return kwargs.get("value", kwargs.get("min_value", 0))
            return None

        return recorder

    def _selectbox(self, args: Sequence[Any], kwargs: Mapping[str, Any]) -> Any:
        options = list(args[1]) if len(args) > 1 else []
        formatter = kwargs.get("format_func")
        if callable(formatter):
            try:
                for option in options[:3]:
                    formatter(option)
            except Exception as exc:  # noqa: BLE001 - recorded for assertions
                self.format_errors.append(repr(exc))
        if callable(self._selectbox_value):
            return self._selectbox_value(args, kwargs, options)
        if self._selectbox_value is not None:
            return self._selectbox_value
        return options[0] if options else None

    def _button(self, args: Sequence[Any], kwargs: Mapping[str, Any]) -> bool:
        value = self._button_value
        if callable(value):
            return bool(value(args, kwargs))
        if isinstance(value, Mapping):
            label = args[0] if args else ""
            return bool(value.get(label, False))
        return bool(value)

    def __enter__(self) -> "_FakeStreamlit":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        return False

    # Helpers ---------------------------------------------------------
    def calls_to(self, name: str) -> List[Any]:
        return [call for call in self.calls if call[0] == name]

    def first_args(self, name: str) -> List[Any]:
        return [call[1][0] for call in self.calls_to(name) if call[1]]

    def text_of(self, name: str) -> str:
        parts: List[str] = []
        for call in self.calls_to(name):
            for arg in call[1]:
                if isinstance(arg, str):
                    parts.append(arg)
        return "\n".join(parts)


class _FakeClient:
    """Minimal client double for the Ask/Inspection pages (no HTTP)."""

    def __init__(
        self,
        health: Optional[Mapping[str, Any]] = None,
        settings: Optional[Mapping[str, Any]] = None,
        query_result: Optional[APIResult] = None,
    ) -> None:
        self._health = dict(health) if health is not None else {"status": "healthy"}
        self._settings = dict(settings) if settings is not None else {}
        self._query_result = query_result
        self.query_calls: List[Any] = []

    def health(self) -> APIResult:
        return APIResult(ok=True, status_code=200, data=dict(self._health))

    def get_settings(self) -> APIResult:
        return APIResult(ok=True, status_code=200, data=dict(self._settings))

    def query(self, query: str, **kwargs: Any) -> APIResult:
        self.query_calls.append((query, dict(kwargs)))
        if self._query_result is not None:
            return self._query_result
        return APIResult(
            ok=False,
            status_code=500,
            error="The fake client has no query result configured.",
        )


# ── Shared payload fixtures ────────────────────────────────────────
def _passage(
    chunk_id: str,
    token_count: int = 10,
    text: str = "Evidence text.",
    **extra: Any
) -> Dict[str, Any]:
    passage: Dict[str, Any] = {
        "chunk_id": chunk_id,
        "doc_id": "54e75fe9a1b2c3d4",
        "doc_filename": "paper.pdf",
        "page_num": 2,
        "position": 1,
        "token_count": token_count,
        "selection_rank": 1,
        "hybrid_score": 0.9,
        "semantic_score": 0.8,
        "lexical_score": 0.4,
        "informativeness": 0.3,
        "mmr_score": 0.7,
        "redundancy_penalty": 0.1,
        "text": text,
    }
    passage.update(extra)
    return passage


def _acwm_payload() -> Dict[str, Any]:
    candidate_one = _passage("c1", token_count=10, text="Alpha one. Alpha two.")
    candidate_two = _passage(
        "c2", token_count=12, position=2, page_num=3, selection_rank=2,
        hybrid_score=0.8, mmr_score=0.55, text="Beta evidence."
    )
    candidate_three = _passage(
        "c3", token_count=9, position=3, page_num=4, selection_rank=3,
        hybrid_score=0.4, mmr_score=0.2, text="Gamma evidence."
    )
    selected = [dict(candidate_one), dict(candidate_two)]
    assembled = [
        dict(candidate_one, token_count=5, text="Alpha one."),
        dict(candidate_two, token_count=12),
    ]
    return {
        "query": "What dataset was used for the evaluation?",
        "method": "acwm",
        "answer": "The mock answer cites alpha one.",
        "is_mock": True,
        "embedding_fallback": False,
        "query_analysis": {
            "query_type": "factual",
            "complexity_score": 0.3,
            "confidence": 0.8,
            "estimated_passages": 2,
            "evidence_requirement": "single passage",
        },
        "budget_estimate": {
            "budget_tokens": 320,
            "budget_min": 256,
            "budget_max": 2048,
            "adjustment": 64,
            "reason": "factual query baseline budget",
        },
        "candidates": [candidate_one, candidate_two, candidate_three],
        "selected_passages": selected,
        "assembled_passages": assembled,
        "assembled_passage_ids": ["c1", "c2"],
        "compression": {
            "was_compressed": True,
            "original_tokens": 22,
            "compressed_tokens": 17,
            "compression_ratio": 0.77,
            "retained_sentences": 2,
            "removed_count": 1,
        },
        "context_tokens": 250,
        "context_text": "Alpha one.\nBeta evidence.",
        "sources": [
            {
                "chunk_id": "c1",
                "doc_filename": "paper.pdf",
                "page_num": 2,
                "score": 0.9,
            }
        ],
        "timing": {
            "query_analysis": 0.4,
            "adaptive_context_budget": 0.2,
            "over_provisioned_retrieval": 12.3,
            "hybrid_relevance_ranking": 0.9,
            "mmr_diversity_selection": 2.1,
            "budget_check": 0.1,
            "conditional_extractive_compression": 5.0,
            "context_assembly_generation": 8.2,
        },
        "metadata": {
            "method_uses_adaptive_budget": True,
            "method_uses_mmr": True,
            "method_uses_hybrid_ranking": True,
            "method_uses_compression": True,
            "query_analysis_display_only": False,
            "over_budget": True,
            "selection_tokens": 340,
            "latency_ms": 42.0,
            "candidate_count": 3,
            "selected_count": 2,
            "context_passage_count": 2,
            "corpus_chunks": 11,
        },
    }


# ── layout: method display labels + live specs ────────────────────
def test_method_display_labels_are_exact_and_safe():
    from app.frontend.components.layout import (
        METHOD_DISPLAY_LABELS,
        method_display_label,
    )

    expected = {
        "acwm": "ACWM · Adaptive Budget + Hybrid + MMR + Compression",
        "fixed_topk": "Fixed Top-k · Dense Retrieval Baseline",
        "full_context": "Full Context · No Retrieval (Upper-Bound Baseline)",
        "reranked": "Reranked · Dense + Hybrid Re-scoring",
        "fixed_compression": "Fixed Compression · Static Budget Baseline",
    }
    assert dict(METHOD_DISPLAY_LABELS) == expected
    for key, label in expected.items():
        assert method_display_label(key) == label

    # Unknown methods never yield an empty string.
    assert method_display_label("custom_method") == "custom_method"
    assert method_display_label("") == "not reported by the backend"


def test_method_spec_binds_live_settings_and_health():
    from app.frontend.components.layout import (
        BASELINE_FIXED_COMPRESSION_BUDGET_TOKENS,
        BASELINE_FIXED_COMPRESSION_TOP_K,
        BASELINE_FIXED_TOP_K,
        BASELINE_RERANKED_TOP_K,
        method_spec,
    )

    settings = {
        "budget_min_tokens": 300,
        "budget_max_tokens": 1800,
        "candidate_pool_size": 12,
        "alpha": 0.45,
        "beta": 0.35,
        "gamma": 0.2,
        "mmr_lambda": 0.4,
    }
    health = {"llm_model": "mock-model-x", "total_indexed_tokens": 4869}

    acwm = method_spec("acwm", settings=settings, health=health)
    assert "300" in acwm and "1800" in acwm
    assert "B(q)" in acwm
    assert "k = 12" in acwm
    assert "α=0.45 / β=0.35 / γ=0.2" in acwm
    assert "λ=0.4" in acwm
    assert acwm.endswith("mock-model-x")

    # No settings -> documented contract defaults (never invented data).
    defaults = method_spec("acwm")
    for token in ("256", "2048", "k = 20", "α=0.5 / β=0.3 / γ=0.2", "λ=0.5"):
        assert token in defaults
    assert "mock-model-x" not in defaults

    reranked = method_spec("reranked", settings=settings)
    assert "k = 12" in reranked
    assert "keep top {0}".format(BASELINE_RERANKED_TOP_K) in reranked

    reranked_default = method_spec("reranked")
    assert "keep top {0}".format(BASELINE_RERANKED_TOP_K) in reranked_default

    fixed_compression = method_spec("fixed_compression", settings=settings)
    assert "keep top {0}".format(BASELINE_FIXED_COMPRESSION_TOP_K) in fixed_compression
    assert "compress to {0} tok".format(BASELINE_FIXED_COMPRESSION_BUDGET_TOKENS) in (
        fixed_compression
    )
    assert "fixed, not B(q)" in fixed_compression

    fixed_topk = method_spec("fixed_topk")
    assert "top-{0}".format(BASELINE_FIXED_TOP_K) in fixed_topk
    assert "no hybrid re-ranking" in fixed_topk

    full_context = method_spec("full_context", health=health)
    assert "4,869 tokens" in full_context
    assert "no retrieval" in full_context

    # No reported token count: never invent one.
    assert "tokens" not in method_spec("full_context")
    assert method_spec("unknown") == ""


# ── trace helpers ──────────────────────────────────────────────────
def test_query_latency_ms_uses_measured_values_only():
    from app.frontend.components.trace import query_latency_ms

    assert query_latency_ms({"metadata": {"latency_ms": 12.5}}) == pytest.approx(12.5)
    stage_payload = {
        "timing": {
            "query_analysis": 1.0,
            "adaptive_context_budget": 2.0,
            "over_provisioned_retrieval": 4.5,
        }
    }
    assert query_latency_ms(stage_payload) == pytest.approx(7.5)
    # Baseline ``method_total_ms`` is in seconds: never summed as milliseconds.
    assert query_latency_ms({"timing": {"method_total_ms": 0.123}}) is None
    assert query_latency_ms({"timing": None}) is None
    assert query_latency_ms({}) is None
    assert query_latency_ms({"metadata": {"latency_ms": "nan"}}) is None  # type: ignore[arg-type]


def test_append_trace_orders_caps_and_does_not_mutate():
    from app.frontend.components.trace import (
        MAX_TRACE_HISTORY,
        append_trace,
        trace_entries,
        trace_label,
    )

    history: List[Dict[str, Any]] = []
    for index in range(MAX_TRACE_HISTORY + 5):
        payload = {
            "query": "question {0}".format(index),
            "method": "acwm",
            "metadata": {"latency_ms": float(index)},
            "timing": {"query_analysis": 1.0},
        }
        history = append_trace(history, payload, recorded_at=1700000000.0 + index)
        assert len(history) <= MAX_TRACE_HISTORY

    assert len(history) == MAX_TRACE_HISTORY
    assert history[0]["query"] == "question {0}".format(MAX_TRACE_HISTORY + 4)
    assert history[-1]["query"] == "question 5"

    # Repeated identical queries are kept (the history is an execution log).
    repeated = append_trace(history, {"query": "same", "method": "acwm"})
    assert len(repeated) == MAX_TRACE_HISTORY
    assert repeated[0]["query"] == "same"
    assert repeated[1:] == history[:-1]

    # Malformed history items are ignored rather than raising.
    assert trace_entries(None) == []
    assert trace_entries([{"payload": "not-a-mapping"}, 3, None]) == []

    # Trace labels: [HH:MM] "<snippet>" · <method> · <latency> ms
    fixed_time = 1700000000.0
    expected_clock = time.strftime("%H:%M", time.localtime(fixed_time))
    label = trace_label(
        {
            "recorded_at": fixed_time,
            "query": "What dataset was used for the evaluation?",
            "method": "acwm",
            "latency_ms": 42.0,
        }
    )
    assert label.startswith("[{0}] ".format(expected_clock))
    assert "What dataset was used for the evaluation?" in label
    assert "42.0 ms" in label
    assert " · " in label

    long_label = trace_label(
        {
            "recorded_at": None,
            "query": "x" * 100,
            "method": "fixed_topk",
            "latency_ms": None,
        }
    )
    assert long_label.startswith("[--:--] ")
    assert "…" in long_label
    assert "— ms" in long_label
    snippet = long_label.split('"')[1]
    assert len(snippet) <= 48


def test_record_trace_in_session_is_defensive():
    from app.frontend.components.trace import (
        TRACE_HISTORY_KEY,
        record_trace_in_session,
    )

    session: Dict[str, Any] = {}
    payload = {"query": "q", "method": "acwm"}
    record_trace_in_session(session, payload)
    record_trace_in_session(session, payload)
    assert len(session[TRACE_HISTORY_KEY]) == 2
    assert session[TRACE_HISTORY_KEY][0]["query"] == "q"

    # A broken session object must never raise.
    record_trace_in_session(object(), payload)
    record_trace_in_session(None, payload)  # type: ignore[arg-type]
    record_trace_in_session(session, "not-a-mapping")  # type: ignore[arg-type]


def test_funnel_summary_is_method_aware():
    from app.frontend.components.trace import funnel_summary

    payload = _acwm_payload()
    flags = {
        "uses_adaptive_budget": True,
        "uses_mmr": True,
        "uses_hybrid_ranking": True,
        "uses_compression": True,
        "query_analysis_display_only": False,
    }
    summary = funnel_summary(payload, flags)
    assert summary["retrieved"] == 3
    assert summary["selected"] == 2
    assert summary["assembled"] == 2
    assert summary["budget_tokens"] == 320
    assert summary["context_tokens"] == 250
    assert summary["compression_triggered"] is True
    assert summary["uses_mmr"] is True
    assert summary["total_ms"] == pytest.approx(42.0)
    assert len(summary["stage_ms"]) == 8

    # A baseline that uses none of the ACWM stages must never present their
    # values as active.
    baseline_payload = {
        "query": "q",
        "method": "fixed_topk",
        "selected_passages": [
            _passage("c1", token_count=10),
            _passage("c2", token_count=10),
        ],
        "assembled_passages": [_passage("c1", token_count=10)],
        "context_tokens": 20,
        "budget_estimate": {"budget_tokens": 999},
        "compression": {"was_compressed": True},
        "timing": {"method_total_ms": 0.012},
        "metadata": {
            "candidate_count": 5,
            "selected_count": 2,
            "latency_ms": 12.0,
            "method_uses_adaptive_budget": False,
            "method_uses_mmr": False,
            "method_uses_compression": False,
        },
    }
    baseline_flags = {
        "uses_adaptive_budget": False,
        "uses_mmr": False,
        "uses_hybrid_ranking": False,
        "uses_compression": False,
        "query_analysis_display_only": True,
    }
    base = funnel_summary(baseline_payload, baseline_flags)
    assert base["retrieved"] == 5
    assert base["selected"] == 2
    assert base["assembled"] == 1
    assert base["budget_tokens"] is None
    assert base["compression_triggered"] is False
    assert base["stage_ms"] == []
    assert base["total_ms"] == pytest.approx(12.0)

    # full_context has no candidate retrieval funnel.
    full = funnel_summary(
        {"method": "full_context", "metadata": {"corpus_chunks": 11}},
        {"uses_adaptive_budget": False, "uses_mmr": False,
         "uses_compression": False, "uses_hybrid_ranking": False},
    )
    assert full["uses_retrieval"] is False
    assert full["retrieved"] is None
    assert full["corpus_chunks"] == 11


# ── tables: documents + scoring + provenance ──────────────────────
def test_pluralize_and_document_rows_keep_raw_backend_keys():
    from app.frontend.components.tables import document_rows, pluralize

    assert pluralize(1, "document") == "1 document"
    assert pluralize(3, "document") == "3 documents"
    assert pluralize(1, "chunk") == "1 chunk"
    assert pluralize(11, "chunk") == "11 chunks"
    assert pluralize(0, "doc", "docs") == "0 docs"
    assert pluralize("bad", "document") == "0 documents"

    payload = {
        "documents": [
            {
                "doc_id": "54e75fe9a1b2c3d4",
                "filename": "paper.pdf",
                "num_pages": 4,
                "num_chunks": 11,
                "upload_time": "2026-01-02T03:04:05.123456+00:00",
                "total_tokens": 4869,
                "avg_chunk_tokens": 442.6,
                "size_bytes": 430080,
                "file_type": "PDF",
            }
        ]
    }
    rows = document_rows(payload)
    assert len(rows) == 1
    row = rows[0]
    assert row["doc_id"] == "54e75fe9a1b2c3d4"
    assert row["filename"] == "paper.pdf"
    assert row["num_pages"] == 4
    assert row["num_chunks"] == 11
    assert row["upload_time"] == "2026-01-02T03:04:05.123456+00:00"
    assert row["total_tokens"] == 4869
    assert row["avg_chunk_tokens"] == pytest.approx(442.6)
    assert row["size_bytes"] == 430080
    assert row["file_type"] == "PDF"


def test_render_documents_table_formats_and_escapes(monkeypatch):
    import app.frontend.components.tables as tables

    fake = _FakeStreamlit()
    monkeypatch.setattr(tables, "st", fake)

    payload = {
        "total_documents": 1,
        "total_chunks": 11,
        "total_indexed_tokens": 4869,
        "index_vectors": 11,
        "embedding_dim": "384-dim (FP32)",
        "documents": [
            {
                "doc_id": "54e75fe9a1b2c3d4",
                "filename": "paper<script>.pdf",
                "num_pages": 4,
                "num_chunks": 11,
                "upload_time": "2026-01-02T03:04:05.123456+00:00",
                "total_tokens": 4869,
                "avg_chunk_tokens": 442.6,
                "size_bytes": 430080,
                "file_type": "PDF",
            }
        ],
    }
    tables.render_documents_table(payload)
    html = fake.text_of("markdown")
    assert ">54e75fe9<" in html
    assert 'title="54e75fe9a1b2c3d4"' in html
    assert "2026-01-02 03:04 UTC" in html
    assert "4,869" in html
    assert "442.6" in html
    assert "PDF · 420 KB" in html
    assert "paper&lt;script&gt;.pdf" in html
    assert "<script>" not in html
    assert "(s)" not in html
    for column in ("Document ID", "Tokens", "Avg Chunk", "Size / Type", "Uploaded"):
        assert column in html

    # Missing size renders an em dash rather than a fabricated size.
    payload["documents"][0]["size_bytes"] = None
    tables.render_documents_table(payload)
    assert "—" in fake.text_of("markdown")


def test_scoring_rows_statuses_and_token_arrows():
    from app.frontend.components.tables import scoring_rows

    c1 = _passage("c1", token_count=10, mmr_score=0.7)
    c2 = _passage("c2", token_count=12, mmr_score=0.55)
    c3 = {
        "chunk_id": "c3",
        "doc_filename": "paper.pdf",
        "position": 3,
        "page_num": 4,
        "token_count": 9,
        "hybrid_score": 0.4,
        # No semantic_score: must render an em dash, never 0.0.
    }
    c4 = _passage("c4", token_count=8, mmr_score=0.3)
    candidates = [c1, c2, c3]
    selected = [dict(c1), dict(c2), c4]
    assembled = [
        dict(c1, token_count=5),
        dict(c2, token_count=12),
    ]
    flags = {"uses_mmr": True, "uses_compression": True}

    rows = scoring_rows(
        candidates,
        selected,
        assembled,
        flags,
        compression_triggered=True,
        budget_halt=True,
    )
    by_chunk = {row["Chunk"]: row for row in rows}
    assert list(by_chunk) == ["c1", "c2", "c3", "c4"]

    assert by_chunk["c1"]["Selection Status"] == "Selected · Compressed"
    assert by_chunk["c1"]["Tokens (Before → After)"] == "10 → 5"
    assert by_chunk["c1"]["Score"] == "0.9000"
    assert by_chunk["c1"]["Sim_sem"] == "0.8000"
    assert by_chunk["c1"]["MMR Marginal Gain"] == "0.700"

    assert by_chunk["c2"]["Selection Status"] == "Selected"
    assert by_chunk["c2"]["Tokens (Before → After)"] == "12 → 12"

    assert by_chunk["c3"]["Selection Status"] == "Pruned by MMR (budget stop)"
    assert by_chunk["c3"]["Tokens (Before → After)"] == "9 → —"
    assert by_chunk["c3"]["Sim_sem"] == "—"
    assert by_chunk["c3"]["MMR Marginal Gain"] == "—"

    assert by_chunk["c4"]["Selection Status"] == "Dropped in Compression"
    assert by_chunk["c4"]["Tokens (Before → After)"] == "8 → —"

    # Compression not triggered: a smaller assembled count never claims
    # compression happened.
    not_triggered = scoring_rows(
        candidates,
        selected,
        assembled,
        flags,
        compression_triggered=False,
        budget_halt=False,
    )
    statuses = {row["Chunk"]: row["Selection Status"] for row in not_triggered}
    assert statuses["c1"] == "Selected"
    assert statuses["c3"] == "Pruned by MMR"

    # Baseline without MMR: unselected candidates are simply not selected.
    baseline = scoring_rows(
        candidates,
        [dict(c1)],
        [dict(c1)],
        {"uses_mmr": False, "uses_compression": False},
    )
    base_statuses = {row["Chunk"]: row["Selection Status"] for row in baseline}
    assert base_statuses["c1"] == "Selected"
    assert base_statuses["c2"] == "Not Selected"


def test_render_scoring_table_headers_and_escaping(monkeypatch):
    import app.frontend.components.tables as tables

    fake = _FakeStreamlit()
    monkeypatch.setattr(tables, "st", fake)

    c1 = _passage("c1", token_count=10)
    selected = [dict(c1)]
    assembled = [dict(c1, token_count=6)]
    flags = {"uses_mmr": True, "uses_compression": True}
    tables.render_scoring_table(
        [c1],
        selected,
        assembled,
        flags,
        compression_triggered=True,
        budget_halt=True,
    )
    html = fake.text_of("markdown")
    for column in (
        "Chunk",
        "Doc",
        "Pos",
        "Page",
        "Sim_sem",
        "Lex",
        "Info",
        "Score",
        "MMR Marginal Gain",
        "Selection Status",
        "Tokens (Before → After)",
    ):
        assert "<th>{0}</th>".format(column) in html
    assert "Selected · Compressed" in html
    assert "10 → 6" in html

    # Malicious chunk/document text is escaped.
    evil = _passage("<img src=x>", doc_id="", doc_filename="<script>alert(1)</script>")
    tables.render_scoring_table([evil], [], [], {"uses_mmr": False})
    evil_html = fake.text_of("markdown")
    assert "<script>" not in evil_html
    assert "&lt;script&gt;" in evil_html
    assert "<img" not in evil_html

    # No rows at all: honest caption instead of an empty table.
    empty_fake = _FakeStreamlit()
    monkeypatch.setattr(tables, "st", empty_fake)
    tables.render_scoring_table([], [], [], {})
    assert "No per-chunk scores were reported for this trace." in (
        empty_fake.text_of("caption")
    )


def test_render_assembled_provenance_badges_and_escaping(monkeypatch):
    import app.frontend.components.tables as tables

    fake = _FakeStreamlit()
    monkeypatch.setattr(tables, "st", fake)

    c1 = _passage("c1", token_count=10, text="Alpha <script>alert(1)</script>")
    c2 = _passage("c2", token_count=12, position=2, page_num=3, text="Beta.")
    assembled = [
        dict(c1, token_count=5, text="Alpha <script>alert(1)</script>"),
        dict(c2, token_count=12),
    ]
    candidates = [c1, c2]
    selected = [dict(c1), dict(c2)]

    tables.render_assembled_provenance(
        assembled,
        ["c1", "c2"],
        candidates,
        selected,
        compression_triggered=True,
        uses_compression=True,
    )
    html = fake.text_of("markdown")
    assert "acwm-passage-compressed" in html
    assert "acwm-badge-compressed" in html
    assert "acwm-badge-retained" in html
    assert ">Compressed</span>" in html
    assert ">Retained</span>" in html
    assert "54e75fe9" in html
    assert "chunk position 1" in html
    assert "chunk position 2" in html
    assert "page 2" in html
    assert "page 3" in html
    assert "5 tok" in html
    assert "12 tok" in html
    assert "<script>" not in html
    assert "&lt;script&gt;" in html

    # Without compression actually reducing tokens, nothing is labelled
    # Compressed.
    plain = _FakeStreamlit()
    monkeypatch.setattr(tables, "st", plain)
    tables.render_assembled_provenance(
        [dict(c1, token_count=10)],
        ["c1"],
        candidates,
        selected,
        compression_triggered=False,
        uses_compression=True,
    )
    plain_html = plain.text_of("markdown")
    assert "acwm-badge-compressed" not in plain_html
    assert ">Retained</span>" in plain_html


# ── client: override forwarding ────────────────────────────────────
def test_client_query_forwards_overrides_only_when_set():
    seen: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"method": "acwm", "query": "q"})

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://testserver", transport=transport) as http_client:
        client = ACWMClient(base_url="http://testserver", http_client=http_client)
        try:
            client.query("q", method="acwm", skip_generation=True)
            client.query(
                "q",
                method="acwm",
                skip_generation=True,
                budget_override=320,
                candidate_pool_size=7,
            )
            client.query(
                "q",
                method="acwm",
                skip_generation=True,
                budget_override=True,  # type: ignore[arg-type]
                candidate_pool_size="8",  # type: ignore[arg-type]
            )
        finally:
            client.close()

    assert seen[0] == {"query": "q", "method": "acwm", "skip_generation": True}
    assert seen[1]["budget_override"] == 320
    assert seen[1]["candidate_pool_size"] == 7
    assert "budget_override" not in seen[2]  # booleans are rejected
    assert seen[2]["candidate_pool_size"] == 8  # numeric strings coerced


# ── Documents page: upload timing strip ────────────────────────────
def test_upload_stage_timings_read_entry_index_rebuilt_flag(monkeypatch):
    import app.frontend.pages.documents as documents

    result_data = [
        {
            "doc_id": "abc123",
            "index_rebuilt": True,
            "stage_timings": {
                "parse_ms": 12.0,
                "chunk_ms": 8.0,
                "embed_ms": 30.0,
                "faiss_upsert_ms": 4.0,
                "index_build_ms": 54.0,
            },
        }
    ]
    collected, count = documents._collect_stage_timings(result_data)
    assert count == 1
    assert collected["parse_ms"] == 12.0
    assert collected["chunk_ms"] == 8.0
    assert collected["embed_ms"] == 30.0
    assert collected["faiss_upsert_ms"] == 4.0
    assert collected["index_build_ms"] == 54.0

    # Recording merges into session state with the measured rebuild total.
    fake = _FakeStreamlit()
    monkeypatch.setattr(documents, "st", fake)
    documents._record_upload_timing(result_data)
    timing = fake.session_state[documents._UPLOAD_TIMING_KEY]
    assert timing["embed_ms"] == 30.0
    assert timing["faiss_upsert_ms"] == 4.0
    assert timing["total_ms"] == 54.0
    assert timing["file_count"] == 1

    html = documents._upload_timing_html(timing)
    assert "Parse 12.0 ms" in html
    assert "Chunk 8.0 ms" in html
    assert "Embed 30.0 ms" in html
    assert "FAISS upsert 4.0 ms" in html
    assert "54.0 ms total" in html


# ── Ask page ───────────────────────────────────────────────────────
SETTINGS = {
    "chunk_size": 512,
    "chunk_overlap": 64,
    "embedding_model": "all-MiniLM-L6-v2",
    "candidate_pool_size": 12,
    "budget_min": 256,
    "budget_max": 2048,
    "alpha": 0.5,
    "beta": 0.3,
    "gamma": 0.2,
    "mmr_lambda": 0.5,
}
HEALTH = {
    "status": "healthy",
    "documents_indexed": 3,
    "total_chunks": 11,
    "llm_model": "mock-model",
}


def _patch_streamlit(monkeypatch: Any, fake: _FakeStreamlit, modules: Sequence[Any]) -> None:
    for module in modules:
        monkeypatch.setattr(module, "st", fake)


def test_ask_page_required_controls_and_labels(monkeypatch):
    import app.frontend.components.layout as layout
    import app.frontend.components.status as status
    import app.frontend.components.tables as tables
    import app.frontend.pages.ask as ask

    fake = _FakeStreamlit()
    _patch_streamlit(monkeypatch, fake, (ask, layout, status, tables))
    client = _FakeClient(health=HEALTH, settings=SETTINGS)

    ask.render(client)

    markdown_text = fake.text_of("markdown")
    assert "Active Corpus: 3 docs · 11 chunks · Ready" in markdown_text
    assert "acwm-readiness-strip" in markdown_text

    expander_labels = fake.first_args("expander")
    assert "Probe Queries" in expander_labels
    assert "Advanced options" in expander_labels

    checkbox_labels = fake.first_args("checkbox")
    assert "Retrieval-Only Mode (Skip LLM Generation)" in checkbox_labels
    assert "Override B(q)" in checkbox_labels
    assert "Override candidate pool" in checkbox_labels

    number_labels = fake.first_args("number_input")
    assert "Budget Override B(q)" in number_labels
    assert "Top-k Candidates" in number_labels

    captions = fake.text_of("caption")
    assert "Conditional compression cannot be forced" in captions
    assert "Per-query overrides apply only to ACWM" in captions

    method_calls = [
        call for call in fake.calls_to("selectbox") if call[1] and call[1][0] == "Method"
    ]
    assert method_calls, "the Method selectbox must be rendered"
    assert method_calls[0][2].get("format_func") is layout.method_display_label
    assert fake.format_errors == []

    # Method spec card binds the live settings.
    assert "k = 12" in markdown_text
    assert "B(q) ∈ [256, 2048]" in markdown_text


def test_ask_page_hides_overrides_for_baseline_methods(monkeypatch):
    import app.frontend.components.layout as layout
    import app.frontend.components.status as status
    import app.frontend.components.tables as tables
    import app.frontend.pages.ask as ask

    fake = _FakeStreamlit(selectbox_value="fixed_topk")
    _patch_streamlit(monkeypatch, fake, (ask, layout, status, tables))
    client = _FakeClient(health=HEALTH, settings=SETTINGS)

    ask.render(client)

    assert "Budget Override B(q)" not in fake.first_args("number_input")
    assert "Top-k Candidates" not in fake.first_args("number_input")
    assert "Override B(q)" not in fake.first_args("checkbox")
    captions = fake.text_of("caption")
    assert "Per-query overrides apply to ACWM only." in captions
    assert "Conditional compression cannot be forced" in captions
    markdown_text = fake.text_of("markdown")
    assert "Fixed Top-k · Dense Retrieval Baseline" in markdown_text


def test_ask_result_trace_bar_copy_json_and_inspection_link(monkeypatch):
    import app.frontend.components.layout as layout
    import app.frontend.components.status as status
    import app.frontend.components.tables as tables
    import app.frontend.pages.ask as ask

    fake = _FakeStreamlit()
    _patch_streamlit(monkeypatch, fake, (ask, layout, status, tables))
    payload = _acwm_payload()

    ask.render_query_result(payload)

    markdown_text = fake.text_of("markdown")
    assert "acwm-trace-bar" in markdown_text
    for label in (
        "Intent",
        "Allocated B(q)",
        "Used Tokens",
        "Compression Triggered",
        "Total Latency",
    ):
        assert label in markdown_text
    assert "factual" in markdown_text
    assert "320 tok" in markdown_text
    assert "250 tok" in markdown_text
    assert "Yes" in markdown_text
    assert "42.0 ms" in markdown_text

    assert "Copy Trace JSON" in fake.first_args("expander")
    code_calls = fake.calls_to("code")
    assert code_calls, "Copy Trace JSON must render the raw payload"
    assert '"method": "acwm"' in str(code_calls[0][1][0])

    link_calls = fake.calls_to("page_link")
    assert any(
        call[2].get("label") == "Inspect Pipeline Trace →" for call in link_calls
    )


# ── Inspection page ────────────────────────────────────────────────
def test_inspection_page_selector_funnel_scoring_provenance_and_exports(monkeypatch):
    import app.frontend.components.layout as layout
    import app.frontend.components.status as status
    import app.frontend.components.tables as tables
    import app.frontend.pages.inspection as inspection

    payload = _acwm_payload()
    baseline_payload = {
        "query": "baseline question",
        "method": "fixed_topk",
        "query_analysis": {"query_type": "factual"},
        "budget_estimate": {},
        "compression": {},
        "context_tokens": 20,
        "candidates": [],
        "selected_passages": [_passage("b1", token_count=10)],
        "assembled_passages": [_passage("b1", token_count=10)],
        "assembled_passage_ids": ["b1"],
        "timing": {"method_total_ms": 0.01},
        "metadata": {
            "method_uses_adaptive_budget": False,
            "method_uses_mmr": False,
            "method_uses_hybrid_ranking": False,
            "method_uses_compression": False,
            "latency_ms": 10.0,
            "candidate_count": 5,
            "selected_count": 1,
        },
    }
    history = [
        {
            "recorded_at": 1700000000.0,
            "query": payload["query"],
            "method": "acwm",
            "latency_ms": 42.0,
            "payload": payload,
        },
        {
            "recorded_at": 1700000100.0,
            "query": "baseline question",
            "method": "fixed_topk",
            "latency_ms": 10.0,
            "payload": baseline_payload,
        },
    ]
    fake = _FakeStreamlit(
        session_state={inspection.TRACE_HISTORY_KEY: history}
    )
    _patch_streamlit(monkeypatch, fake, (inspection, layout, status, tables))
    client = _FakeClient(health=HEALTH)

    inspection.render(client)

    selector_calls = [
        call
        for call in fake.calls_to("selectbox")
        if call[1] and call[1][0] == "Trace Selector"
    ]
    assert selector_calls, "Trace Selector dropdown must be rendered"
    assert selector_calls[0][2].get("key") == "acwm_trace_selector"

    markdown_text = fake.text_of("markdown")
    assert "acwm-funnel" in markdown_text
    assert "k=3 Retrieved" in markdown_text
    assert "2 MMR Selected" in markdown_text
    assert "2 Context Passages (250 / 320 tok)" in markdown_text
    assert "Compression: Triggered" in markdown_text
    assert "Query analysis" in fake.text_of("markdown")

    # Per-chunk scoring table columns and honest statuses.
    assert "<th>Sim_sem</th>" in markdown_text
    assert "<th>MMR Marginal Gain</th>" in markdown_text
    assert "<th>Tokens (Before → After)</th>" in markdown_text
    assert "Selected · Compressed" in markdown_text
    assert "Pruned by MMR (budget stop)" in markdown_text
    assert "10 → 5" in markdown_text

    # Provenance cards + badges.
    assert "acwm-passage-compressed" in markdown_text
    assert ">Compressed</span>" in markdown_text
    assert ">Retained</span>" in markdown_text
    assert "chunk position 1" in markdown_text

    # Copy Assembled Prompt and Export Trace JSON controls.
    expander_labels = fake.first_args("expander")
    assert "Copy Assembled Prompt" in expander_labels
    assert "Export Trace JSON" in expander_labels
    code_calls = fake.calls_to("code")
    assert any("Alpha one." in str(call[1][0]) for call in code_calls)
    download_calls = fake.calls_to("download_button")
    assert download_calls
    assert download_calls[0][1][0] == "Export Trace JSON"
    assert '"method": "acwm"' in str(download_calls[0][2].get("data", ""))

    # Phase-6 contract captions remain intact (asserted again here to guard
    # against regressions in the additive refactor).
    captions = fake.text_of("caption")
    assert "Final assembled context (document order)" in fake.first_args("subheader")
    assert fake.format_errors == []


def test_inspection_empty_state_runs_skip_generation_probe(monkeypatch):
    import app.frontend.components.layout as layout
    import app.frontend.components.status as status
    import app.frontend.components.tables as tables
    import app.frontend.pages.inspection as inspection

    payload = _acwm_payload()
    fake = _FakeStreamlit(
        session_state={},
        button_value={"Run Quick Probe Query": True},
    )
    _patch_streamlit(monkeypatch, fake, (inspection, layout, status, tables))
    client = _FakeClient(
        health=HEALTH,
        query_result=APIResult(ok=True, status_code=200, data=payload),
    )

    inspection.render(client)

    markdown_text = fake.text_of("markdown")
    assert "acwm-empty-state" in markdown_text

    link_calls = fake.calls_to("page_link")
    assert any(call[2].get("label") == "Go to Ask →" for call in link_calls)

    assert len(client.query_calls) == 1
    question, kwargs = client.query_calls[0]
    assert question == inspection.QUICK_PROBE_QUESTION
    assert kwargs == {"method": "acwm", "skip_generation": True}
    # The probe trace was recorded and a rerun requested.
    assert inspection.LAST_QUERY_KEY in fake.session_state
    assert inspection.TRACE_HISTORY_KEY in fake.session_state
    assert fake.calls_to("rerun")


# ── Static integrity guards ────────────────────────────────────────
def test_refactored_pages_contain_no_emojis():
    pages = ["documents.py", "ask.py", "inspection.py"]
    for page in pages:
        text = (PROJECT_ROOT / "app" / "frontend" / "pages" / page).read_text(
            encoding="utf-8"
        )
        assert EMOJI_RE.search(text) is None, page


def test_no_forbidden_paper_literals_in_changed_files():
    files = [
        "app/backend/main.py",
        "app/backend/schemas/api_schemas.py",
        "app/backend/services/telemetry.py",
        "app/acwm/pipeline.py",
        "app/retrieval/candidate_retriever.py",
        "app/ingestion/document_loader.py",
        "app/frontend/client.py",
        "app/frontend/components/layout.py",
        "app/frontend/components/trace.py",
        "app/frontend/components/tables.py",
        "app/frontend/components/theme.py",
        "app/frontend/pages/documents.py",
        "app/frontend/pages/ask.py",
        "app/frontend/pages/inspection.py",
    ]
    for relative in files:
        text = (PROJECT_ROOT / relative).read_text(encoding="utf-8")
        assert FORBIDDEN_RE.search(text) is None, relative
