"""Phase 5 — scientific-integrity and phase-boundary guardrails for the UI.

These tests encode the invariants that keep the dashboard honest:

* the frontend never imports backend code (HTTP only) and never pulls in
  heavyweight or browser-automation dependencies;
* the benchmark endpoint returns genuinely measured metrics (no invented
  numbers, ``paper_reported`` always empty) and the UI shows the honest
  fallback / mock warnings the payload justifies;
* settings notices are session-scoped and require re-uploading after chunking
  changes; API keys are display-only and never submitted;
* every page keeps the ``render(client)`` contract and a ``__main__`` guard.

Offline: the one endpoint test uses the shared ``api_client`` fixture, so all
storage goes to ``tmp_path`` and ``repo_data_guard`` watches ``data/``.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

from app.frontend.client import ACWMClient

pytestmark = pytest.mark.usefixtures("repo_data_guard")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "app" / "frontend"
PAGES_DIR = FRONTEND_DIR / "pages"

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

FORBIDDEN_IMPORT_NAMES = ("torch", "sentence_transformers", "playwright", "react")

_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+")


def _frontend_sources():
    """Yield ``(path, source)`` for every Python file under ``app/frontend``."""
    for path in sorted(FRONTEND_DIR.rglob("*.py")):
        yield path, path.read_text(encoding="utf-8")


def _import_lines(source):
    """Return the ``import``/``from`` lines of *source* only."""
    return [line for line in source.splitlines() if _IMPORT_RE.match(line)]


# ── Dependency boundaries ──────────────────────────────────────────
def test_frontend_never_imports_backend_modules():
    offenders = []
    for path, source in _frontend_sources():
        for line in _import_lines(source):
            if "app.backend" in line:
                offenders.append((str(path.relative_to(PROJECT_ROOT)), line.strip()))
        # Also catch a dynamic import hidden in a string.
        if "import app.backend" in source or "from app.backend" in source:
            offenders.append((str(path.relative_to(PROJECT_ROOT)), "loose app.backend reference"))
    assert offenders == []


def test_frontend_imports_stay_lightweight():
    offenders = []
    for path, source in _frontend_sources():
        for line in _import_lines(source):
            normalised = line.replace("-", "_").lower()
            for forbidden in FORBIDDEN_IMPORT_NAMES:
                if re.search(r"\b{0}\b".format(forbidden), normalised):
                    offenders.append(
                        (str(path.relative_to(PROJECT_ROOT)), forbidden, line.strip())
                    )
    assert offenders == []

    # The fallback warning legitimately *names* sentence-transformers in prose:
    # the scan above must stay import-only so this string is still allowed.
    status_source = (FRONTEND_DIR / "components" / "status.py").read_text(encoding="utf-8")
    assert "sentence-transformers" in status_source
    assert not any(
        "sentence-transformers" in line for line in _import_lines(status_source)
    )


# ── Benchmark is measured, never fabricated ────────────────────────
def test_benchmark_returns_measured_results_and_ui_shows_integrity_warnings(api_client):
    from app.frontend.pages.baselines import (
        BENCHMARK_PHASE6_NOTICE,
        benchmark_unavailable,
    )
    from app.frontend.client import (
        BENCHMARK_FALLBACK_WARNING,
        BENCHMARK_MOCK_WARNING,
        benchmark_integrity_warnings,
    )

    client = ACWMClient(http_client=api_client)

    # No corpus + no fixture request: an actionable 400, not a Phase-6 refusal.
    refused = client.benchmark(methods=["acwm", "fixed_topk"], num_samples=2)
    assert refused.ok is False
    assert refused.status_code == 400
    assert refused.data is None
    assert "No documents indexed" in refused.error_text()
    assert benchmark_unavailable(refused) is False

    result = client.benchmark(
        methods=["acwm", "fixed_topk"],
        num_samples=2,
        use_builtin_fixture=True,
    )

    assert result.ok is True
    assert result.status_code == 200
    payload = result.data
    assert payload["paper_reported"] == {}
    assert set(payload["results"]) == {"acwm", "fixed_topk"}
    assert payload["num_queries"] == 2

    # Unavailable LLM-judged metrics are reported as None, never as a number.
    for method, row in payload["results"].items():
        assert row["method_name"] == method
        assert row["answer_relevance"] is None
        assert row["faithfulness"] is None
        assert "answer_relevance" in row["unavailable_metrics"]
        assert "faithfulness" in row["unavailable_metrics"]
        assert isinstance(row["context_tokens"], (int, float))
        assert isinstance(row["latency_ms"], (int, float))

    # The warnings shown by the UI are exactly the caveats the payload justifies.
    warnings = benchmark_integrity_warnings(payload)
    expected = []
    if payload["embedding_fallback"]:
        expected.append(BENCHMARK_FALLBACK_WARNING)
    if payload["is_mock"]:
        expected.append(BENCHMARK_MOCK_WARNING)
    assert warnings == expected
    # The mock caveat is unconditional for this provider ...
    assert BENCHMARK_MOCK_WARNING in warnings
    # ... and the fallback caveat tracks the reported flag exactly.
    assert (BENCHMARK_FALLBACK_WARNING in warnings) is payload["embedding_fallback"]

    # The legacy "not implemented" notice names no metric and is not reused.
    assert "Phase 6" in BENCHMARK_PHASE6_NOTICE
    notice = BENCHMARK_PHASE6_NOTICE.lower()
    for metric_name in (
        "answer_relevance",
        "faithfulness",
        "evidence_coverage",
        "recall",
        "token_reduction",
        "latency",
    ):
        assert metric_name not in notice


# ── Settings page notices and secret handling ──────────────────────
def test_settings_page_explains_session_scope_and_rechunking():
    import app.frontend.pages.settings as settings_page

    source = Path(settings_page.__file__).read_text(encoding="utf-8")
    assert "session-scoped" in source
    assert "re-uploading" in source

    session_notice = getattr(settings_page, "_SESSION_NOTICE", "")
    chunking_notice = getattr(settings_page, "_CHUNKING_NOTICE", "")
    assert "session-scoped" in session_notice
    assert "re-uploading" in chunking_notice


def test_render_secrets_is_display_only():
    import app.frontend.pages.settings as settings_page

    assert callable(settings_page.render_secrets)
    source = inspect.getsource(settings_page.render_secrets)
    lowered = source.lower()
    # Masked password inputs ...
    assert "password" in lowered
    # ... and explicitly never submitted to the backend.
    assert "not sent" in lowered or "never submitted" in lowered


# ── Page contract ──────────────────────────────────────────────────
@pytest.mark.parametrize("page_name", PAGE_NAMES)
def test_each_page_defines_render_and_main_guard(page_name):
    path = PAGES_DIR / "{0}.py".format(page_name)
    source = path.read_text(encoding="utf-8")

    assert "def render(client" in source
    assert 'if __name__ == "__main__":' in source

    module = __import__(
        "app.frontend.pages.{0}".format(page_name), fromlist=["render"]
    )
    assert callable(module.render)
    parameters = list(inspect.signature(module.render).parameters.values())
    assert len(parameters) == 1
    assert parameters[0].name == "client"
