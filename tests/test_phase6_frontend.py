"""Phase 6 — frontend helpers and pages (no browser, no Streamlit server).

Streamlit is replaced by a small recording double (the same technique the
Phase-5 page tests use), so these tests exercise the real page/component code
without a runtime, a browser or a network. Nothing here reads or writes files
outside ``tmp_path``.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

import pytest

from app.frontend.client import (
    BENCHMARK_FALLBACK_WARNING,
    BENCHMARK_MOCK_WARNING,
    APIResult,
    benchmark_integrity_warnings,
)
from app.frontend.components.charts import METHOD_LABELS, method_metric_figure
from app.frontend.components.tables import (
    assembled_passage_rows,
    render_assembled_passages_table,
)

pytestmark = pytest.mark.usefixtures("repo_data_guard")

QUERY = "What dataset was used for the evaluation?"


# ── Recording Streamlit double ─────────────────────────────────────
class _FakeStreamlit:
    """Streamlit stand-in that records calls instead of rendering."""

    def __init__(self, submit: bool = True) -> None:
        self.calls: List[Any] = []
        self.session_state: Dict[str, Any] = {}
        self._submit = submit

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def recorder(*args: Any, **kwargs: Any) -> Any:
            self.calls.append((name, args, kwargs))
            if name == "columns":
                count = int(args[0]) if args else 1
                return [self for _ in range(count)]
            if name in ("expander", "form", "spinner"):
                return self
            if name == "form_submit_button":
                return self._submit
            if name == "multiselect":
                return ["acwm"]
            if name == "number_input":
                return 10
            if name == "text_input":
                return "dev"
            if name == "checkbox":
                return False
            return None

        return recorder

    def __enter__(self) -> "_FakeStreamlit":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        return False

    def calls_to(self, name: str) -> List[Any]:
        return [call for call in self.calls if call[0] == name]

    def texts(self, name: str) -> List[str]:
        return [str(call[1][0]) for call in self.calls_to(name) if call[1]]


class _FakeClient:
    """Client double returning canned payloads (no HTTP at all)."""

    def __init__(self, benchmark: Any = None) -> None:
        self._benchmark = benchmark
        self.benchmark_calls: List[Dict[str, Any]] = []

    def health(self) -> APIResult:
        return APIResult(ok=True, status_code=200, data={"status": "healthy"})

    def benchmark(self, **kwargs: Any) -> APIResult:
        self.benchmark_calls.append(dict(kwargs))
        return self._benchmark


def _passage(chunk_id: str, filename: str = "paper.txt", rank: int = 1) -> Dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "doc_filename": filename,
        "page_num": 1,
        "selection_rank": rank,
        "hybrid_score": 0.9,
        "semantic_score": 0.8,
        "lexical_score": 0.4,
        "informativeness": 0.3,
        "mmr_score": 0.7,
        "redundancy_penalty": 0.1,
        "text": "text for {0}".format(chunk_id),
    }


BENCHMARK_PAYLOAD: Dict[str, Any] = {
    "results": {
        "acwm": {
            "method_name": "acwm",
            "answer_relevance": None,
            "faithfulness": None,
            "evidence_coverage": 0.5,
            "recall_at_5": 1.0,
            "context_tokens": 100.0,
            "latency_ms": 12.0,
            "token_reduction_pct": 0.0,
            "unavailable_metrics": ["answer_relevance", "faithfulness"],
        },
        "fixed_topk": {
            "method_name": "fixed_topk",
            "answer_relevance": None,
            "faithfulness": None,
            "evidence_coverage": None,
            "recall_at_5": 1.0,
            "context_tokens": 300.0,
            "latency_ms": 5.0,
            "token_reduction_pct": 66.6,
            "unavailable_metrics": [
                "answer_relevance",
                "faithfulness",
                "evidence_coverage",
            ],
        },
    },
    "num_queries": 2,
    "paper_reported": {},
    "comparison": {"note": "measured, not paper-reported"},
    "metadata": {
        "run_id": "acwm_run_1",
        "timestamp": "2026-01-01T00:00:00Z",
        "llm_provider": "mock",
        "is_mock": True,
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_fallback": True,
        "chunk_size": 512,
        "chunk_overlap": 64,
        "seed": 42,
        "source": "builtin_fixture",
    },
    "embedding_fallback": True,
    "is_mock": True,
}


# ── Tables: assembled passage order ───────────────────────────────
def test_assembled_passage_rows_follow_the_id_order_and_surface_unknown_ids():
    passages = [_passage("c2"), _passage("c1"), _passage("c3")]

    rows = assembled_passage_rows(passages, ["c3", "c1", "missing", "c2"])

    assert [row["chunk_id"] for row in rows] == ["c3", "c1", "missing", "c2"]
    assert [row["document_position"] for row in rows] == [1, 2, 3, 4]
    assert [row["resolved"] for row in rows] == [True, True, False, True]
    # The unknown id is surfaced, never dropped and never invented.
    assert rows[2]["doc_filename"] == ""
    assert rows[2]["text"] == ""
    assert rows[2]["page_num"] is None
    assert rows[2]["selection_rank"] is None
    # Resolved rows keep the backend metadata.
    assert rows[0]["text"] == "text for c3"
    assert rows[1]["doc_filename"] == "paper.txt"

    assert assembled_passage_rows(passages, []) == []
    assert assembled_passage_rows(passages, None) == []  # type: ignore[arg-type]
    # No passage objects at all: the ids are still surfaced as unresolved rows.
    without_passages = assembled_passage_rows(None, ["c1"])  # type: ignore[arg-type]
    assert [row["chunk_id"] for row in without_passages] == ["c1"]
    assert without_passages[0]["resolved"] is False


def test_assembled_passage_rows_keep_duplicate_ids_in_place():
    rows = assembled_passage_rows([_passage("c1")], ["c1", "c1"])

    assert [row["chunk_id"] for row in rows] == ["c1", "c1"]
    assert [row["document_position"] for row in rows] == [1, 2]
    assert all(row["resolved"] is True for row in rows)


def test_render_assembled_passages_table_warns_instead_of_dropping(monkeypatch):
    import app.frontend.components.tables as tables

    fake = _FakeStreamlit()
    monkeypatch.setattr(tables, "st", fake)

    render_assembled_passages_table(
        [_passage("c1")], ["c1", "ghost-chunk"]
    )

    warnings = fake.texts("warning")
    assert len(warnings) == 1
    assert "ghost-chunk" in warnings[0]
    assert "instead of being dropped" in warnings[0]

    dataframes = fake.calls_to("dataframe")
    assert len(dataframes) == 1
    rendered = dataframes[0][1][0]
    assert [row["Chunk ID"] for row in rendered] == ["c1", "ghost-chunk"]

    empty = _FakeStreamlit()
    monkeypatch.setattr(tables, "st", empty)
    render_assembled_passages_table([], [])
    assert empty.calls_to("info")
    assert empty.calls_to("dataframe") == []


# ── Integrity warnings ────────────────────────────────────────────
def test_benchmark_integrity_warnings_report_both_flags():
    both = benchmark_integrity_warnings({"embedding_fallback": True, "is_mock": True})

    assert both == [BENCHMARK_FALLBACK_WARNING, BENCHMARK_MOCK_WARNING]
    assert len(both) == 2

    assert benchmark_integrity_warnings(
        {"embedding_fallback": False, "is_mock": False}
    ) == []
    assert benchmark_integrity_warnings({}) == []


def test_benchmark_integrity_warnings_read_nested_metadata():
    nested = benchmark_integrity_warnings(
        {"metadata": {"embedding_fallback": True, "is_mock": True}}
    )
    assert nested == [BENCHMARK_FALLBACK_WARNING, BENCHMARK_MOCK_WARNING]

    only_mock = benchmark_integrity_warnings({"metadata": {"is_mock": True}})
    assert only_mock == [BENCHMARK_MOCK_WARNING]

    top_level_wins = benchmark_integrity_warnings(
        {"embedding_fallback": True, "metadata": {"embedding_fallback": True}}
    )
    assert top_level_wins == [BENCHMARK_FALLBACK_WARNING]


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(None, id="none"),
        pytest.param("not-a-mapping", id="string"),
        pytest.param(["is_mock"], id="list"),
        pytest.param({"metadata": "nope"}, id="string-metadata"),
        pytest.param({"metadata": None, "is_mock": False}, id="none-metadata"),
        pytest.param({"is_mock": "yes"}, id="string-flag"),
        pytest.param({"is_mock": 0, "embedding_fallback": 0}, id="zero-flags"),
    ],
)
def test_benchmark_integrity_warnings_never_raise(payload):
    warnings = benchmark_integrity_warnings(payload)
    assert isinstance(warnings, list)


# ── Charts: a missing metric stays a gap ──────────────────────────
def test_method_metric_figure_leaves_none_metrics_as_gaps():
    results = {
        "acwm": {"context_tokens": 100.0},
        "fixed_topk": {"context_tokens": None},
        "reranked": {"context_tokens": 5.0},
    }

    figure = method_metric_figure(results, "context_tokens", "Tokens", "Tokens")

    assert len(figure.data) == 1
    y_values = list(figure.data[0].y)
    x_values = list(figure.data[0].x)

    assert None in y_values
    assert 100.0 in y_values
    assert x_values[y_values.index(None)] == METHOD_LABELS["fixed_topk"]
    # A gap is never rendered as a fabricated 0.
    assert 0 not in y_values and 0.0 not in y_values


def test_method_metric_figure_is_empty_when_nothing_was_measured():
    figure = method_metric_figure(
        {"acwm": {"recall_at_5": None}}, "recall_at_5", "Recall@5", "Recall@5"
    )

    assert list(figure.data) == []
    assert figure.layout.annotations


# ── Baselines page: success path ──────────────────────────────────
def test_baselines_page_renders_measured_results_and_warnings(monkeypatch):
    import app.frontend.pages.baselines as baselines

    fake = _FakeStreamlit(submit=True)
    monkeypatch.setattr(baselines, "st", fake)
    monkeypatch.setattr(baselines, "render_page_header", lambda *a, **k: None)
    monkeypatch.setattr(baselines, "render_offline_banner", lambda *a, **k: None)

    client = _FakeClient(APIResult(ok=True, status_code=200, data=BENCHMARK_PAYLOAD))
    baselines.render(client)

    # The Phase-5 "not implemented" notice must never appear on a live run.
    assert baselines.BENCHMARK_PHASE6_NOTICE not in repr(fake.calls)

    warnings = fake.texts("warning")
    assert warnings == [BENCHMARK_FALLBACK_WARNING, BENCHMARK_MOCK_WARNING]

    dataframes = fake.calls_to("dataframe")
    assert len(dataframes) == 1
    rows = dataframes[0][1][0]
    assert [row["Method"] for row in rows] == [
        METHOD_LABELS["acwm"],
        METHOD_LABELS["fixed_topk"],
    ]
    assert rows[0]["Context tokens"] == 100.0
    # A None metric is omitted, never rendered as 0.
    assert "Answer relevance" not in rows[0]
    assert "Evidence coverage" not in rows[1]
    assert "evidence_coverage" in rows[1]["Unavailable metrics"]

    # Four comparison charts, one caption per chart.
    assert len(fake.calls_to("plotly_chart")) == 4

    captions = fake.texts("caption")
    assert "No paper-reported values are used." in captions
    assert any("Measured by the backend on 2 queries" in text for text in captions)

    expanders = [call[1][0] for call in fake.calls_to("expander") if call[1]]
    assert "Run metadata (provenance)" in expanders
    written = fake.texts("write")
    assert any("Run id: acwm_run_1" in line for line in written)
    assert any("Source: builtin_fixture" in line for line in written)

    assert client.benchmark_calls
    assert client.benchmark_calls[0]["use_builtin_fixture"] is False


def test_baselines_page_surfaces_an_actionable_400(monkeypatch):
    import app.frontend.pages.baselines as baselines

    fake = _FakeStreamlit(submit=True)
    monkeypatch.setattr(baselines, "st", fake)
    monkeypatch.setattr(baselines, "render_page_header", lambda *a, **k: None)
    monkeypatch.setattr(baselines, "render_offline_banner", lambda *a, **k: None)
    monkeypatch.setattr(baselines, "render_error", lambda *a, **k: None)

    client = _FakeClient(
        APIResult(
            ok=False,
            status_code=400,
            error="No documents indexed. Upload documents or request the built-in fixture.",
            detail="No documents indexed. Upload documents or request the built-in fixture.",
        )
    )
    baselines.render(client)

    infos = fake.texts("info")
    assert any("Use built-in fixture" in text for text in infos)
    assert fake.calls_to("dataframe") == []
    assert fake.calls_to("warning") == []
    assert baselines.BENCHMARK_PHASE6_NOTICE not in repr(fake.calls)


# ── Inspection page: baseline payload shows document order, no MMR ─
def _inspection_payload(method: str, flags: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "query": QUERY,
        "method": method,
        "metadata": dict(flags, method=method),
        "query_analysis": {
            "query_type": "factual",
            "complexity_score": 0.2,
            "evidence_requirement": "single",
            "estimated_passages": 1,
            "confidence": 0.9,
        },
        "budget_estimate": {
            "budget_tokens": 256,
            "budget_min": 256,
            "budget_max": 2048,
            "adjustment": 0.0,
            "reason": "factual",
        },
        "candidates": [_passage("c2"), _passage("c1")],
        "selected_passages": [_passage("c3", rank=1), _passage("c1", rank=2)],
        "compression": {
            "was_compressed": False,
            "original_tokens": 120,
            "compressed_tokens": 120,
            "compression_ratio": 1.0,
            "retained_sentences": 0,
            "removed_count": 0,
        },
        "context_tokens": 120,
        "assembled_passage_ids": ["c1", "c2", "c3"],
        "assembled_passages": [_passage("c1"), _passage("c2"), _passage("c3")],
        "context_text": "[1] text\n\n[2] text\n\n[3] text",
    }


def test_inspection_page_baseline_payload_renders_document_order_without_mmr(monkeypatch):
    import app.frontend.pages.inspection as inspection

    fake = _FakeStreamlit()
    monkeypatch.setattr(inspection, "st", fake)
    monkeypatch.setattr(inspection, "render_page_header", lambda *a, **k: None)
    monkeypatch.setattr(inspection, "render_offline_banner", lambda *a, **k: None)

    mmr_calls: List[Any] = []

    def explode(*args: Any, **kwargs: Any) -> Any:  # pragma: no cover - must not run
        mmr_calls.append(args or kwargs)
        raise AssertionError("MMR must not be plotted for a non-MMR method")

    monkeypatch.setattr(inspection, "mmr_figure", explode)

    captured: Dict[str, Any] = {}

    def capture_table(passages: Sequence[Mapping[str, Any]], ids: Sequence[str]) -> None:
        captured["passages"] = list(passages)
        captured["ids"] = list(ids)

    monkeypatch.setattr(inspection, "render_assembled_passages_table", capture_table)
    monkeypatch.setattr(inspection, "render_passages_table", lambda passages: None)

    payload = _inspection_payload(
        "fixed_topk",
        {
            "method_uses_mmr": False,
            "method_uses_adaptive_budget": False,
            "method_uses_compression": False,
            "method_uses_hybrid_ranking": False,
            "query_analysis_display_only": True,
        },
    )
    fake.session_state[inspection.LAST_QUERY_KEY] = payload

    inspection.render(_FakeClient())

    assert mmr_calls == []
    captions = fake.texts("caption")
    assert "This method does not use MMR selection." in captions
    assert "No MMR scores exist for this method, so none are plotted." in captions
    assert "This method does not use hybrid relevance ranking." in captions
    assert any(
        "does not use conditional extractive compression" in text for text in captions
    )
    assert any(
        "Diagnostic only: this method does not use an adaptive context budget." in text
        for text in captions
    )

    assert captured["ids"] == payload["assembled_passage_ids"]
    assert captured["passages"] == payload["assembled_passages"]

    subheaders = fake.texts("subheader")
    assert "Final assembled context (document order)" in subheaders


def test_inspection_page_acwm_payload_plots_mmr(monkeypatch):
    import app.frontend.pages.inspection as inspection

    fake = _FakeStreamlit()
    monkeypatch.setattr(inspection, "st", fake)
    monkeypatch.setattr(inspection, "render_page_header", lambda *a, **k: None)
    monkeypatch.setattr(inspection, "render_offline_banner", lambda *a, **k: None)
    monkeypatch.setattr(inspection, "render_assembled_passages_table", lambda *a: None)
    monkeypatch.setattr(inspection, "render_passages_table", lambda passages: None)

    mmr_calls: List[Any] = []
    monkeypatch.setattr(
        inspection, "mmr_figure", lambda selected: mmr_calls.append(list(selected))
    )
    monkeypatch.setattr(
        inspection, "relevance_breakdown_figure", lambda candidates: None
    )

    payload = _inspection_payload("acwm", {})
    fake.session_state[inspection.LAST_QUERY_KEY] = payload

    inspection.render(_FakeClient())

    # ACWM does runstage 5: the MMR chart is drawn for it.
    assert len(mmr_calls) == 1
    assert [passage["chunk_id"] for passage in mmr_calls[0]] == ["c3", "c1"]
    captions = fake.texts("caption")
    assert "This method does not use MMR selection." not in captions
