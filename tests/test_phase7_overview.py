"""Phase 7 — Overview telemetry, live stage binding and config provenance.

Streamlit is replaced by the same small recording double the Phase-5/6 page
tests use, so the real Overview helpers run without a server, a browser or a
network.  ``GET /stats`` is exercised through an ``httpx.MockTransport``.

Offline and deterministic: ``LLM_PROVIDER=mock`` (set by ``conftest``), no
network, no live app restart, no writes outside ``tmp_path``.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import httpx
import pytest

from app.frontend.client import ACWMClient, APIResult

pytestmark = pytest.mark.usefixtures("repo_data_guard")

#: Mixed budget aliases on purpose: ``budget_min`` + ``budget_max_tokens``.
SETTINGS: Dict[str, Any] = {
    "alpha": 0.45,
    "beta": 0.35,
    "gamma": 0.2,
    "mmr_lambda": 0.35,
    "candidate_pool_size": 12,
    "chunk_size": 512,
    "chunk_overlap": 64,
    "budget_min": 300,
    "budget_max_tokens": 1024,
    "embedding_model": "all-MiniLM-L6-v2",
    "llm_provider": "mock",
    "llm_available": True,
    "vector_store_type": "faiss",
}

#: Warm ``/health`` payload with every Phase-7 telemetry field populated.
HEALTH_WARM: Dict[str, Any] = {
    "status": "healthy",
    "version": "1.0.0",
    "llm_provider": "mock",
    "llm_model": "deterministic-mock",
    "llm_available": True,
    "documents_indexed": 2,
    "total_chunks": 7,
    "embedding_model": "all-MiniLM-L6-v2",
    "vector_store": "faiss",
    "vector_store_index": "IndexFlatIP",
    "vector_store_metric": "cosine",
    "embedding_fallback": False,
    "embedding_dim": "384-dim (FP32)",
    "total_indexed_tokens": 2048,
    "avg_chunk_tokens": 412.5,
    "index_size_mb": 0.0161,
    "pipeline_runs": 3,
    "avg_retrieval_latency_ms": 12.34,
    "compression_trigger_rate": 50.0,
    "mean_budget_utilization": 62.5,
}

#: Cold backend: nothing indexed and no pipeline run yet.
HEALTH_COLD: Dict[str, Any] = {
    "status": "healthy",
    "documents_indexed": 0,
    "total_chunks": 0,
    "total_indexed_tokens": 0,
    "avg_chunk_tokens": 0.0,
    "index_size_mb": 0.0,
    "pipeline_runs": 0,
    "avg_retrieval_latency_ms": None,
    "compression_trigger_rate": None,
    "mean_budget_utilization": None,
}

REQUIRED_SNAPSHOT_KEYS = (
    "alpha",
    "beta",
    "gamma",
    "mmr_lambda",
    "budget_min_tokens",
    "budget_max_tokens",
    "candidate_pool_size",
    "chunk_size",
    "chunk_overlap",
    "embedding_model",
    "llm_provider",
    "llm_model",
)


# ── Recording Streamlit double ─────────────────────────────────────
class _FakeStreamlit:
    """Streamlit stand-in that records calls instead of rendering."""

    def __init__(self) -> None:
        self.calls: List[Any] = []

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

    def html(self) -> str:
        """Return every ``st.markdown`` payload concatenated."""
        return " ".join(self.texts("markdown"))


class _OverviewClient:
    """Client double returning canned ``/health`` and ``/settings`` results."""

    def __init__(self, health: APIResult, settings: APIResult) -> None:
        self._health = health
        self._settings = settings

    def health(self) -> APIResult:
        return self._health

    def get_settings(self) -> APIResult:
        return self._settings


# ── Live stage binding ─────────────────────────────────────────────
def test_stage_formulas_bind_the_active_settings():
    from app.frontend.components.layout import stage_formulas

    formulas = stage_formulas(SETTINGS)

    assert len(formulas) == 8
    assert formulas[0] == "5 query types"
    # Budget aliases (budget_min + budget_max_tokens) both resolve.
    assert formulas[1] == "300–1024 tokens"
    assert formulas[2] == "k = 12"
    assert formulas[3] == "0.45·Sim_sem + 0.35·Lex + 0.2·Info"
    assert formulas[4] == "λ = 0.35"
    # Stages without a reported setting keep the paper's chip verbatim.
    assert formulas[5] == "|C| ≥ B(q)"
    assert formulas[7] == "document order → prompt → LLM"


def test_stage_formulas_fall_back_to_the_static_definitions():
    from app.frontend.components.layout import _STAGE_FORMULAS, stage_formulas

    assert stage_formulas() == list(_STAGE_FORMULAS)
    assert stage_formulas(None) == list(_STAGE_FORMULAS)
    assert stage_formulas("not-a-mapping") == list(_STAGE_FORMULAS)  # type: ignore[arg-type]

    partial = stage_formulas({"alpha": 0.6})
    assert partial[1] == "B(q) = B_min + f(q)"
    assert partial[2] == "k = 20 candidates"
    assert partial[3] == "S = α·Sim_sem + β·Lex + γ·Info"
    assert partial[4] == "M = S − λ·max Sim(p, p′)"


def test_render_stage_flow_binds_live_values_and_works_without_arguments(monkeypatch):
    import app.frontend.components.layout as layout

    warm = _FakeStreamlit()
    monkeypatch.setattr(layout, "st", warm)
    layout.render_stage_flow(SETTINGS)

    html = warm.html()
    assert "acwm-stage-flow" in html
    assert "300–1024 tokens" in html
    assert "k = 12" in html
    assert "0.45·Sim_sem + 0.35·Lex + 0.2·Info" in html
    assert "λ = 0.35" in html
    # All eight numbered cards are rendered.
    for number in range(1, 9):
        assert ">{0:02d}<".format(number) in html

    fallback = _FakeStreamlit()
    monkeypatch.setattr(layout, "st", fallback)
    layout.render_stage_flow()

    fallback_html = fallback.html()
    assert "acwm-stage-flow" in fallback_html
    assert "B(q) = B_min + f(q)" in fallback_html
    assert "k = 20 candidates" in fallback_html
    assert "S = α·Sim_sem + β·Lex + γ·Info" in fallback_html
    assert "M = S − λ·max Sim(p, p′)" in fallback_html


# ── Corpus / index telemetry ───────────────────────────────────────
def test_index_size_is_formatted_in_clean_units():
    import app.frontend.pages.overview as overview

    assert overview._format_index_size(0) == "0 KB"
    assert overview._format_index_size(0.0) == "0 KB"
    assert overview._format_index_size(None) == "0 KB"
    assert overview._format_index_size("nope") == "0 KB"
    assert overview._format_index_size(0.0161) == "16.5 KB"
    assert overview._format_index_size(2.5) == "2.50 MB"


def test_health_summary_renders_corpus_telemetry(monkeypatch):
    import app.frontend.pages.overview as overview

    fake = _FakeStreamlit()
    monkeypatch.setattr(overview, "st", fake)

    overview.render_health_summary(
        HEALTH_WARM, APIResult(ok=True, status_code=200)
    )

    html = fake.html()
    assert "384-dim (FP32)" in html
    assert "2048" in html
    assert "412.5" in html
    assert "16.5 KB" in html
    # The existing cards are preserved.
    assert "GET /health" in html
    assert "deterministic-mock" in html


def test_health_summary_renders_empty_fields_gracefully(monkeypatch):
    import app.frontend.pages.overview as overview

    fake = _FakeStreamlit()
    monkeypatch.setattr(overview, "st", fake)

    overview.render_health_summary(HEALTH_COLD)

    html = fake.html()
    assert "0 KB" in html
    assert "0" in html
    assert "—" in html

    not_a_mapping = _FakeStreamlit()
    monkeypatch.setattr(overview, "st", not_a_mapping)
    overview.render_health_summary("nope")  # type: ignore[arg-type]
    assert not_a_mapping.texts("info")


# ── Pipeline telemetry row ─────────────────────────────────────────
def test_pipeline_telemetry_cold_start_shows_dashes_and_zero_runs(monkeypatch):
    import app.frontend.pages.overview as overview

    fake = _FakeStreamlit()
    monkeypatch.setattr(overview, "st", fake)

    overview.render_pipeline_telemetry(HEALTH_COLD)

    assert "Pipeline Telemetry" in fake.texts("subheader")
    assert "0 runs · awaiting the first ACWM query." in fake.texts("caption")

    html = fake.html()
    assert "0 runs" in html
    assert "—" in html
    assert "12.34 ms" not in html
    assert "50.0%" not in html


def test_pipeline_telemetry_warm_state_shows_measured_values(monkeypatch):
    import app.frontend.pages.overview as overview

    fake = _FakeStreamlit()
    monkeypatch.setattr(overview, "st", fake)

    overview.render_pipeline_telemetry(HEALTH_WARM)

    assert "Pipeline Telemetry" in fake.texts("subheader")
    assert (
        "3 runs · rolling averages over this backend session."
        in fake.texts("caption")
    )

    html = fake.html()
    assert "12.34 ms" in html
    assert "50.0%" in html
    assert "62.5%" in html
    assert "3 runs" in html
    assert "—" not in html


def test_pipeline_telemetry_missing_measurement_is_not_zero(monkeypatch):
    import app.frontend.pages.overview as overview

    fake = _FakeStreamlit()
    monkeypatch.setattr(overview, "st", fake)

    overview.render_pipeline_telemetry(
        {"pipeline_runs": 2, "avg_retrieval_latency_ms": None}
    )

    html = fake.html()
    assert "2 runs" in html
    assert "—" in html
    assert "0.00 ms" not in html
    assert "0.0%" not in html

    not_a_mapping = _FakeStreamlit()
    monkeypatch.setattr(overview, "st", not_a_mapping)
    overview.render_pipeline_telemetry(None)  # type: ignore[arg-type]
    assert not_a_mapping.texts("info")


# ── Configuration provenance ───────────────────────────────────────
def test_config_badge_text_and_json_snapshot(monkeypatch):
    import app.frontend.pages.overview as overview

    fake = _FakeStreamlit()
    monkeypatch.setattr(overview, "st", fake)

    overview.render_settings_summary(SETTINGS, HEALTH_WARM)

    html = fake.html()
    assert "Config State: Ephemeral (In-Memory)" in html
    # The old plain-text footer is gone.
    assert "Session-scoped settings" not in html

    code_calls = fake.calls_to("code")
    assert len(code_calls) == 1
    json_text = code_calls[0][1][0]
    assert code_calls[0][2].get("language") == "json"

    snapshot = json.loads(json_text)
    for key in REQUIRED_SNAPSHOT_KEYS:
        assert key in snapshot, key

    assert snapshot["alpha"] == pytest.approx(0.45)
    assert snapshot["beta"] == pytest.approx(0.35)
    assert snapshot["gamma"] == pytest.approx(0.2)
    assert snapshot["mmr_lambda"] == pytest.approx(0.35)
    assert snapshot["budget_min_tokens"] == 300
    assert snapshot["budget_max_tokens"] == 1024
    assert snapshot["candidate_pool_size"] == 12
    assert snapshot["chunk_size"] == 512
    assert snapshot["chunk_overlap"] == 64
    assert snapshot["embedding_model"] == "all-MiniLM-L6-v2"
    assert snapshot["llm_provider"] == "mock"
    assert snapshot["llm_model"] == "deterministic-mock"


def test_config_snapshot_is_absent_without_settings_and_omits_unknown_model():
    import app.frontend.pages.overview as overview

    assert overview.config_snapshot("nope") == {}  # type: ignore[arg-type]

    without_health = overview.config_snapshot(SETTINGS)
    assert "llm_model" not in without_health
    assert without_health["llm_provider"] == "mock"

    blank_model = overview.config_snapshot(SETTINGS, {"llm_model": "   "})
    assert "llm_model" not in blank_model

    assert overview.config_json_text(SETTINGS) == json.dumps(without_health, indent=2)


# ── Overview page composition ──────────────────────────────────────
def test_overview_renders_the_stage_flow_outside_any_expander(monkeypatch):
    import app.frontend.components.layout as layout
    import app.frontend.pages.overview as overview

    fake = _FakeStreamlit()
    monkeypatch.setattr(overview, "st", fake)
    monkeypatch.setattr(layout, "st", fake)

    client = _OverviewClient(
        health=APIResult(ok=True, status_code=200, data=dict(HEALTH_WARM)),
        settings=APIResult(ok=True, status_code=200, data=dict(SETTINGS)),
    )
    overview.render(client)

    expanders = [str(call[1][0]) for call in fake.calls_to("expander") if call[1]]
    assert "Copy Config JSON" in expanders
    assert not any("How ACWM works" in title for title in expanders)
    assert not any("eight stages" in title for title in expanders)

    html = fake.html()
    assert "acwm-stage-flow" in html
    assert "300–1024 tokens" in html
    assert "λ = 0.35" in html
    assert "Config State: Ephemeral (In-Memory)" in html
    assert "Pipeline Telemetry" in fake.texts("subheader")


# ── Client: GET /stats ─────────────────────────────────────────────
def test_stats_client_method_calls_the_stats_endpoint():
    seen: Dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        return httpx.Response(
            200, json={"status": "healthy", "pipeline_runs": 2}
        )

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(
        transport=transport, base_url="http://testserver"
    )
    client = ACWMClient(base_url="http://testserver", http_client=http_client)
    try:
        result = client.stats()
    finally:
        client.close()

    assert seen == {"method": "GET", "path": "/stats"}
    assert result.ok is True
    assert result.status_code == 200
    assert result.data["pipeline_runs"] == 2
