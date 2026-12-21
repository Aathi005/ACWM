"""Phase 6 — scientific-integrity guardrails for the benchmark path.

Two independent invariants are enforced here:

* no production file under ``app/`` contains the paper's reported scores
  (``84.6`` / ``43.6`` / ``1038``) as a numeric literal, so a paper figure can
  never leak into a measured result;
* ``paper_reported`` is never populated — neither by the harness (source and
  runtime) nor by the backend response builder.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

import pytest

from app.evaluation import benchmark as benchmark_module
from app.evaluation import reproducibility as reproducibility_module
from app.evaluation.benchmark import run_benchmark
from app.evaluation.qasper import builtin_fixture
from tests.phase6_fixtures import make_settings

pytestmark = pytest.mark.usefixtures("repo_data_guard")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
BACKEND_MAIN = APP_DIR / "backend" / "main.py"

#: The paper's reported figures. None of them may appear in production code.
FORBIDDEN_LITERALS = ("84.6", "43.6", "1038")
FORBIDDEN_RE = re.compile(r"(?<![\d.])(?:{0})(?![\d])".format("|".join(FORBIDDEN_LITERALS)))

#: Packages whose job is to measure, not to quote.
MEASUREMENT_PACKAGES = (
    APP_DIR / "evaluation",
    APP_DIR / "baselines",
    APP_DIR / "backend",
    APP_DIR / "frontend",
)

SCANNED_SUFFIXES = (".py", ".md")


def _production_files(root: Path) -> List[Path]:
    """Every production source file under *root* (excluding caches)."""
    files: List[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SCANNED_SUFFIXES:
            continue
        if "__pycache__" in path.parts:
            continue
        files.append(path)
    return files


def _offenders(root: Path) -> List[str]:
    found: List[str] = []
    resolved_root = root.resolve()
    for path in _production_files(root):
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            label = str(path.resolve().relative_to(resolved_root.parent))
        except ValueError:  # pragma: no cover - defensive label only
            label = str(path)
        for lineno, line in enumerate(text.splitlines(), start=1):
            if FORBIDDEN_RE.search(line):
                found.append("{0}:{1}: {2}".format(label, lineno, line.strip()))
    return found


# ── No paper scores in production code ────────────────────────────
def test_no_paper_reported_scores_are_hardcoded_anywhere_in_app():
    offenders = _offenders(APP_DIR)

    assert offenders == [], (
        "paper-reported scores must never appear in production code:\n"
        + "\n".join(offenders)
    )


@pytest.mark.parametrize(
    "package",
    [
        pytest.param("evaluation", id="app/evaluation"),
        pytest.param("baselines", id="app/baselines"),
        pytest.param("backend", id="app/backend"),
        pytest.param("frontend", id="app/frontend"),
    ],
)
def test_measurement_packages_never_embed_benchmark_literals(package):
    root = APP_DIR / package
    assert root.is_dir(), package

    assert _offenders(root) == []


def test_scan_can_actually_find_the_forbidden_literals(tmp_path):
    # Guard against a silently broken regex: the scanner must be sharp.
    sample = tmp_path / "sample.py"
    sample.write_text(
        'RESULT = 84.6\nOTHER = 43.6\nTOKENS = 1038\nSAFE = 0.8461\n',
        encoding="utf-8",
    )

    found = _offenders(tmp_path)

    assert len(found) == 3
    assert all("SAFE" not in line for line in found)


# ── paper_reported is never populated ─────────────────────────────
def test_harness_source_never_mentions_paper_reported():
    for module in (benchmark_module, reproducibility_module):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "paper_reported" not in source, module.__name__


def test_backend_builder_only_ever_passes_an_empty_paper_reported():
    source = BACKEND_MAIN.read_text(encoding="utf-8")
    assignments = re.findall(r"paper_reported\s*=\s*([^,\n)]+)", source)

    assert assignments, "the backend response builder must set paper_reported"
    for value in assignments:
        assert value.strip() == "{}", assignments


def test_benchmark_run_result_has_no_paper_reported_payload(tmp_path):
    samples, chunks = builtin_fixture()

    run = run_benchmark(
        samples[:1],
        chunks,
        methods=["acwm", "fixed_topk"],
        settings=make_settings(tmp_path),
        output_dir=None,
        seed=42,
    )

    dumped = run.model_dump()
    assert "paper_reported" not in dumped
    # Every published number came from a record of this run.
    assert dumped["num_queries"] == 1
    assert set(dumped["results"]) == {"acwm", "fixed_topk"}
    for row in dumped["results"].values():
        assert "method_name" in row
        assert "unavailable_metrics" in row


def test_live_benchmark_response_never_reports_paper_values(api_client):
    response = api_client.post(
        "/benchmark", json={"use_builtin_fixture": True, "num_samples": 1}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["paper_reported"] == {}
    # Nothing in the measured block is labelled as paper-reported.
    for row in body["results"].values():
        assert "paper_reported" not in row
        assert "source" not in row


def test_frontend_never_labels_a_paper_value_as_measured():
    """The baselines page must not print paper-reported values as results."""
    from app.frontend.pages import baselines

    source = Path(baselines.__file__).read_text(encoding="utf-8")
    flattened = " ".join(source.split())
    assert "paper_reported" in source
    # The empty-payload branch states the policy verbatim ...
    assert "No paper-reported values are used." in source
    # ... and the results table is built from ``results`` only, so a populated
    # paper_reported block is described, never rendered as measured metrics.
    assert "results_table_rows(results)" in flattened
    assert "results_table_rows(reported" not in flattened
