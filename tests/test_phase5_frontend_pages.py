"""Phase 5 — Streamlit pages and components, tested without a Streamlit server.

The dashboard is import-only here (``main()`` is never called by the unit
tests).  Pure helpers (validation, payload mapping, chart builders, table row
builders, the benchmark-501 branch) are exercised directly, and one optional
``AppTest`` smoke test runs the real dashboard plus all seven page scripts with
the backend deliberately unreachable (``http://127.0.0.1:1``) to prove the UI
never raises when the backend is offline.

Offline and deterministic: ``LLM_PROVIDER=mock``, no network, no sleeps.
Storage only ever goes to ``tmp_path`` through ``backend_env``/``api_client``;
``repo_data_guard`` fails any test that writes into ``data/``.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import httpx
import plotly.graph_objects as go
import pytest

from app.frontend.client import ACWMClient, APIResult

pytestmark = pytest.mark.usefixtures("repo_data_guard")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "app" / "frontend"
PAGES_DIR = FRONTEND_DIR / "pages"
DASHBOARD_PATH = FRONTEND_DIR / "dashboard.py"

PAGE_NAMES = (
    "overview",
    "documents",
    "ask",
    "inspection",
    "baselines",
    "evaluation",
    "about",
    "settings",
)


# ── Module imports ─────────────────────────────────────────────────
def test_frontend_modules_import_without_a_streamlit_runtime():
    import app.frontend.dashboard as dashboard
    from app.frontend.components import charts, layout, status, tables, validation
    from app.frontend.pages import (
        about,
        ask,
        baselines,
        documents,
        evaluation,
        inspection,
        overview,
        settings,
    )

    modules = (
        about,
        ask,
        baselines,
        documents,
        evaluation,
        inspection,
        overview,
        settings,
    )
    for module in modules:
        assert callable(module.render), module.__name__
        parameters = list(inspect.signature(module.render).parameters.values())
        assert len(parameters) == 1, (module.__name__, parameters)
        assert parameters[0].name == "client"

    assert callable(dashboard.main)
    for component in (charts, layout, status, tables, validation):
        assert component.__name__.startswith("app.frontend.components.")


# ── Dashboard entry-point contract ─────────────────────────────────
def test_dashboard_main_is_a_zero_arg_phase1_entry_point():
    import app.frontend.dashboard as dashboard

    assert callable(dashboard.main)
    assert list(inspect.signature(dashboard.main).parameters) == []

    source = Path(dashboard.__file__).read_text(encoding="utf-8")
    assert "def main() -> None" in source
    assert "app.backend" not in source

    lines = source.splitlines()
    guards = [i for i, line in enumerate(lines) if line.strip() == 'if __name__ == "__main__":']
    assert len(guards) == 1
    assert lines[guards[0] + 1].strip() == "main()"
    assert sum(1 for line in lines if line.strip() == "main()") == 1

    # set_page_config must run inside main(), never at import time.
    assert source.index("def main() -> None") < source.index("st.set_page_config")

    # No top-level Streamlit widget/layout calls (import must be side-effect free).
    tree = ast.parse(source)
    top_level_calls = []
    for statement in tree.body:
        if isinstance(
            statement,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom),
        ):
            continue
        for node in ast.walk(statement):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "st"
            ):
                top_level_calls.append(ast.dump(node.func))
    assert top_level_calls == []


# ── Status component ───────────────────────────────────────────────
def test_embedding_fallback_warning_only_for_fallback_health():
    from app.frontend.components.status import (
        EMBEDDING_FALLBACK_WARNING,
        embedding_fallback_warning,
    )

    warning = embedding_fallback_warning({"embedding_fallback": True})
    assert isinstance(warning, str) and warning.strip()
    assert "deterministic fallback embeddings" in warning
    assert "sentence-transformers" in warning

    assert embedding_fallback_warning({"embedding_fallback": False}) is None
    assert embedding_fallback_warning({}) is None
    assert embedding_fallback_warning(None) is None  # type: ignore[arg-type]
    assert embedding_fallback_warning(["not", "a", "mapping"]) is None  # type: ignore[arg-type]
    assert embedding_fallback_warning("healthy") is None  # type: ignore[arg-type]

    assert "deterministic fallback embeddings" in EMBEDDING_FALLBACK_WARNING
    assert "sentence-transformers" in EMBEDDING_FALLBACK_WARNING
    assert warning == EMBEDDING_FALLBACK_WARNING


# ── Validation + payload mapping ───────────────────────────────────
def test_validate_settings_accepts_defaults():
    from app.frontend.components.validation import validate_settings

    assert validate_settings({}) == []
    defaults = {
        "alpha": 0.5,
        "beta": 0.3,
        "gamma": 0.2,
        "mmr_lambda": 0.5,
        "budget_min_tokens": 256,
        "budget_max_tokens": 2048,
        "chunk_size": 512,
        "chunk_overlap": 64,
        "llm_provider": "mock",
        "embedding_model": "all-MiniLM-L6-v2",
    }
    assert validate_settings(defaults) == []


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"alpha": 0.9, "beta": 0.3, "gamma": 0.2}, id="weights-do-not-sum-to-one"),
        pytest.param({"mmr_lambda": 1.5}, id="mmr-lambda-out-of-range"),
        pytest.param(
            {"budget_min_tokens": 2048, "budget_max_tokens": 256},
            id="budget-min-above-max",
        ),
        pytest.param({"chunk_size": 128, "chunk_overlap": 128}, id="overlap-not-smaller"),
        pytest.param({"llm_provider": "not-a-provider"}, id="unknown-provider"),
        pytest.param({"embedding_model": "   "}, id="empty-embedding-model"),
    ],
)
def test_validate_settings_reports_each_invalid_field(overrides):
    from app.frontend.components.validation import validate_settings

    values = {
        "alpha": 0.5,
        "beta": 0.3,
        "gamma": 0.2,
        "mmr_lambda": 0.5,
        "budget_min_tokens": 256,
        "budget_max_tokens": 2048,
        "chunk_size": 512,
        "chunk_overlap": 64,
        "llm_provider": "mock",
        "embedding_model": "all-MiniLM-L6-v2",
    }
    values.update(overrides)

    errors = validate_settings(values)
    assert len(errors) >= 1
    assert all(isinstance(error, str) and error.strip() for error in errors)

    if "budget_min_tokens" in overrides:
        assert any("budget_max_tokens" in error for error in errors)
    if "llm_provider" in overrides:
        assert any("llm_provider" in error for error in errors)
    if "embedding_model" in overrides:
        assert any("embedding_model" in error for error in errors)
    if "mmr_lambda" in overrides:
        assert any("mmr_lambda" in error for error in errors)
    if "chunk_size" in overrides:
        assert any("chunk_overlap" in error for error in errors)


def test_validate_settings_flags_weight_sum_explicitly():
    from app.frontend.components.validation import validate_settings

    errors = validate_settings({"alpha": 0.9, "beta": 0.3, "gamma": 0.2})
    assert any("alpha + beta + gamma" in error for error in errors)


def test_settings_payload_maps_budget_aliases_and_drops_blanks():
    from app.frontend.components.validation import settings_payload

    payload = settings_payload(
        {
            "alpha": 0.4,
            "beta": None,
            "gamma": 0.2,
            "mmr_lambda": 0.3,
            "budget_min": 300,
            "budget_max_tokens": 1024,
            "llm_provider": " mock ",
            "embedding_model": "   ",
            "chunk_size": None,
        }
    )

    assert payload["budget_min_tokens"] == 300
    assert payload["budget_max_tokens"] == 1024
    assert "budget_min" not in payload
    assert "budget_max" not in payload
    # None and blank strings are dropped so partial forms never clobber state.
    assert "beta" not in payload
    assert "embedding_model" not in payload
    assert "chunk_size" not in payload
    assert payload["llm_provider"] == "mock"
    assert payload["alpha"] == pytest.approx(0.4)
    # Unknown UI fields never reach the API payload.
    assert settings_payload({"unknown_field": 1}) == {}
    assert settings_payload(None) == {}  # type: ignore[arg-type]


# ── Baselines page: 501 handling, no fabricated metrics ────────────
class _FakeStreamlit:
    """Tiny Streamlit stand-in that records calls instead of rendering."""

    def __init__(self, submit=True):
        self.calls = []
        self._submit = submit

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def recorder(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            if name == "form_submit_button":
                return self._submit
            if name == "multiselect":
                return ["acwm"]
            if name == "number_input":
                return 10
            if name == "text_input":
                return "dev"
            if name in ("expander", "form", "spinner"):
                return self
            return None

        return recorder

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def calls_to(self, name):
        return [call for call in self.calls if call[0] == name]


class _FakeClient:
    """Client double returning a canned benchmark 501."""

    def __init__(self, benchmark_result):
        self._benchmark_result = benchmark_result

    def health(self):
        return APIResult(ok=True, status_code=200, data={"status": "healthy"})

    def benchmark(self, methods=None, num_samples=10, dataset_split="dev"):
        return self._benchmark_result


def test_benchmark_unavailable_detection():
    from app.frontend.pages.baselines import (
        BENCHMARK_PHASE6_NOTICE,
        benchmark_unavailable,
        render_measured_results,
    )

    assert benchmark_unavailable(APIResult(ok=False, status_code=501)) is True
    assert benchmark_unavailable(APIResult(ok=True, status_code=200)) is False
    assert benchmark_unavailable(APIResult(ok=False, status_code=500)) is False
    assert "Phase 6" in BENCHMARK_PHASE6_NOTICE
    assert callable(render_measured_results)


def test_baselines_501_path_renders_notice_without_any_metric(monkeypatch):
    import app.frontend.pages.baselines as baselines

    fake_st = _FakeStreamlit(submit=True)
    monkeypatch.setattr(baselines, "st", fake_st)
    monkeypatch.setattr(baselines, "render_page_header", lambda *a, **k: None)
    monkeypatch.setattr(baselines, "render_offline_banner", lambda *a, **k: None)

    client = _FakeClient(
        APIResult(
            ok=False,
            status_code=501,
            error="Not implemented yet: Phase 6",
            detail="Benchmark evaluation is not implemented yet",
        )
    )
    baselines.render(client)

    info_calls = fake_st.calls_to("info")
    assert [call[1][0] for call in info_calls] == [baselines.BENCHMARK_PHASE6_NOTICE]
    # No table, no metric widgets, no fabricated 0.0 values anywhere.
    assert fake_st.calls_to("dataframe") == []
    assert fake_st.calls_to("metric") == []
    assert fake_st.calls_to("error") == []
    rendered_text = repr(fake_st.calls)
    assert "0.0" not in rendered_text
    assert "not implemented" not in rendered_text.lower()


def test_evaluation_page_reports_no_measured_results():
    import app.frontend.pages.evaluation as evaluation

    assert evaluation.MEASURED_RESULTS_AVAILABLE is False
    source = Path(evaluation.__file__).read_text(encoding="utf-8")
    assert "paper_reported" not in source


# ── Charts component ───────────────────────────────────────────────
def test_charts_stage_order_matches_backend_timing_keys():
    from app.frontend.components.charts import ACWM_STAGES, STAGE_LABELS

    assert ACWM_STAGES == [
        "query_analysis",
        "adaptive_context_budget",
        "over_provisioned_retrieval",
        "hybrid_relevance_ranking",
        "mmr_diversity_selection",
        "budget_check",
        "conditional_extractive_compression",
        "context_assembly_generation",
    ]
    assert len(ACWM_STAGES) == 8
    assert set(ACWM_STAGES) <= set(STAGE_LABELS)
    assert all(str(label).strip() for label in STAGE_LABELS.values())


def test_charts_are_defensive_on_empty_input():
    from app.frontend.components.charts import (
        budget_vs_actual_figure,
        empty_figure,
        mmr_figure,
        relevance_breakdown_figure,
        stage_latency_figure,
    )

    figures = [
        budget_vs_actual_figure(0, 0),
        relevance_breakdown_figure([]),
        mmr_figure([]),
        stage_latency_figure({}),
        empty_figure("x"),
        relevance_breakdown_figure([{}]),
        mmr_figure([{"chunk_id": "c1"}]),
        stage_latency_figure({"query_analysis": 1.5}),
        budget_vs_actual_figure(None, "not-a-number"),  # type: ignore[arg-type]
    ]
    for figure in figures:
        assert isinstance(figure, go.Figure)


# ── Tables component ───────────────────────────────────────────────
def test_table_row_builders_are_defensive():
    from app.frontend.components.tables import (
        chunk_rows,
        document_rows,
        passage_rows,
    )

    assert document_rows({}) == []
    assert document_rows({"documents": None}) == []  # type: ignore[arg-type]
    assert chunk_rows({"chunks": None}) == []
    assert chunk_rows({}) == []
    assert passage_rows([]) == []
    assert passage_rows(None) == []  # type: ignore[arg-type]


def test_table_row_builders_keep_raw_backend_keys():
    from app.frontend.components.tables import (
        chunk_rows,
        document_rows,
        passage_rows,
    )

    documents = document_rows(
        {
            "documents": [
                {
                    "doc_id": "doc-1",
                    "filename": "paper.txt",
                    "num_pages": 2,
                    "num_chunks": 3,
                    "upload_time": "2026-01-01T00:00:00",
                }
            ],
            "total_documents": 1,
            "total_chunks": 3,
        }
    )
    assert len(documents) == 1
    assert documents[0]["doc_id"] == "doc-1"
    assert documents[0]["filename"] == "paper.txt"
    assert documents[0]["num_pages"] == 2
    assert documents[0]["num_chunks"] == 3
    assert documents[0]["upload_time"] == "2026-01-01T00:00:00"

    chunks = chunk_rows(
        {
            "doc_id": "doc-1",
            "filename": "paper.txt",
            "num_chunks": 1,
            "chunks": [
                {
                    "chunk_id": "chunk-1",
                    "doc_id": "doc-1",
                    "doc_filename": "paper.txt",
                    "text": "QASPER was the dataset.",
                    "page_num": None,
                    "position": 0,
                    "token_count": 7,
                }
            ],
        }
    )
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "chunk-1"
    assert chunks[0]["doc_id"] == "doc-1"
    assert chunks[0]["doc_filename"] == "paper.txt"
    assert chunks[0]["position"] == 0
    assert chunks[0]["token_count"] == 7

    passages = passage_rows(
        [
            {
                "chunk_id": "chunk-1",
                "text": "QASPER was the dataset.",
                "doc_filename": "paper.txt",
                "page_num": 3,
                "selection_rank": 1,
                "hybrid_score": 0.97,
                "semantic_score": 1.0,
                "lexical_score": 0.5,
                "informativeness": 0.84,
                "mmr_score": 0.97,
                "redundancy_penalty": 0.0,
            }
        ]
    )
    assert len(passages) == 1
    row = passages[0]
    assert row["chunk_id"] == "chunk-1"
    assert row["doc_filename"] == "paper.txt"
    assert row["selection_rank"] == 1
    assert row["hybrid_score"] == pytest.approx(0.97)
    assert row["semantic_score"] == pytest.approx(1.0)
    assert row["lexical_score"] == pytest.approx(0.5)
    assert row["informativeness"] == pytest.approx(0.84)
    assert row["mmr_score"] == pytest.approx(0.97)
    assert row["redundancy_penalty"] == pytest.approx(0.0)


# ── Scientific integrity: no fabricated scores in the UI ───────────
def _float_literals(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    literals = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            literals.append((node.lineno, node.value))
    return literals


@pytest.mark.parametrize("page_name", ["baselines", "evaluation", "about"])
def test_pages_contain_no_plausible_hardcoded_metric(page_name):
    path = PAGES_DIR / "{0}.py".format(page_name)
    suspicious = [
        (line, value) for line, value in _float_literals(path) if 0.0 < value < 1.0
    ]
    assert suspicious == [], (
        "float literal in the plausible metric range (0.0, 1.0) in {path}: {found}".format(
            path=path.name, found=suspicious
        )
    )


# ── Documents page: per-file isolation ─────────────────────────────
class _FakeUpload:
    """Minimal ``UploadedFile`` double (``name`` + ``getvalue``)."""

    def __init__(self, name, payload=None, error=None):
        self.name = name
        self._payload = payload
        self._error = error

    def getvalue(self):
        if self._error is not None:
            raise self._error
        return self._payload


def test_documents_handle_uploads_skips_bad_files_and_keeps_good_ones(api_client, monkeypatch):
    import streamlit as st

    import app.frontend.pages.documents as documents

    captured = {}

    def capture_table(data, *args, **kwargs):
        captured["rows"] = data

    monkeypatch.setattr(documents.st, "rerun", lambda *args, **kwargs: None)
    monkeypatch.setattr(documents.st, "dataframe", capture_table)

    client = ACWMClient(http_client=api_client)
    files = [
        _FakeUpload("notes.csv", error=RuntimeError("unreadable in the browser")),
        _FakeUpload("ok.txt", b"Uploaded from the documents page. QASPER was the dataset."),
    ]
    try:
        documents._handle_uploads(client, files)  # must never raise

        rows = captured["rows"]
        assert len(rows) == 2
        assert rows[0]["File"] == "notes.csv"
        assert rows[0]["Status"] == "Skipped"
        assert ".txt" in rows[0]["Message"]
        assert rows[1]["File"] == "ok.txt"
        assert rows[1]["Status"] == "Uploaded"

        listing = client.list_documents()
        assert listing.ok is True
        assert listing.data["total_documents"] == 1
        assert listing.data["documents"][0]["filename"] == "ok.txt"
    finally:
        for key in ("acwm_flash_messages", "acwm_upload_report"):
            try:
                del st.session_state[key]
            except Exception:  # noqa: BLE001 - best-effort cleanup only
                pass


# ── Optional: true Streamlit script-run smoke test ─────────────────
def _raise_connect_error(request):
    """Transport handler that fails exactly like a refused TCP connection."""
    raise httpx.ConnectError("connection refused (offline smoke test)", request=request)


def test_dashboard_runs_all_pages_with_the_backend_offline(monkeypatch):
    """Run the real dashboard + all seven page scripts with an offline backend.

    ``BACKEND_URL``/``API_URL`` are pinned to the unreachable
    ``http://127.0.0.1:1``.  A real refused socket costs ~2 s per call on this
    Windows host (an httpx/anyio connect delay, unrelated to ACWM), which would
    make the seven script runs take ~40 s.  The transport is therefore injected
    with an ``httpx.MockTransport`` that raises the very same
    ``httpx.ConnectError`` a refused connection produces; every layer above the
    socket (client, status widget, pages) is exercised unchanged.
    """

    from streamlit.testing.v1 import AppTest

    import app.frontend.client as frontend_client

    monkeypatch.setenv("BACKEND_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("API_URL", "http://127.0.0.1:1")

    def offline_get_client(base_url=None, http_client=None):
        transport = httpx.MockTransport(_raise_connect_error)
        return frontend_client.ACWMClient(
            base_url="http://127.0.0.1:1",
            http_client=httpx.Client(
                transport=transport, base_url="http://127.0.0.1:1"
            ),
        )

    monkeypatch.setattr(frontend_client, "get_client", offline_get_client)

    app_test = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=60)
    app_test.run()
    assert [repr(exc.value) for exc in app_test.exception] == []

    # Prove the run really reached the client: the offline banner is rendered.
    offline_messages = [str(element.value) for element in app_test.sidebar.error]
    assert any("Cannot reach the ACWM backend" in message for message in offline_messages)

    for name in PAGE_NAMES:
        app_test.switch_page("pages/{0}.py".format(name))
        app_test.run()
        assert [repr(exc.value) for exc in app_test.exception] == [], name
