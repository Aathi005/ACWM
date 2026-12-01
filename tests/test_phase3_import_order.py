"""Phase 3 — fresh-interpreter import-order (entry point) regression tests.

The real entry points are ``python run.py backend`` (``app.backend.main``) and
``python run.py frontend``. In a *fresh* interpreter, importing
``app.backend.main`` first used to raise::

    ImportError: cannot import name 'get_llm_provider' from partially
    initialized module 'app.generation.llm_interface'

because of the cycle ``app.backend.main -> app.generation.llm_interface ->
app.acwm.__init__ -> app.acwm.pipeline -> app.generation.llm_interface``.

In-process tests cannot see this: pytest has usually imported
``app.acwm.schemas`` through an earlier test module, so the cycle is already
broken. Each case below therefore runs in a **separate interpreter** via
``python -c`` with a clean module table, asserting the import graph is
order-independent.

Strict Python 3.9.6: ``from __future__ import annotations`` plus ``typing``;
no ``X | Y`` and no lowercase builtin generics at runtime. No network calls, no
sleeps, no global import-state mutation in the pytest process.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import pytest

#: Repository root (``tests/`` is one level below it).
REPO_ROOT = Path(__file__).resolve().parents[1]

#: (case id, ``python -c`` source) — each runs in a brand-new interpreter.
ENTRY_ORDERS: List[Tuple[str, str]] = [
    # The real backend entry point: must never be broken by the ACWM imports.
    ("backend-main", "import app.backend.main"),
    # The module that sits at the centre of the import cycle.
    ("llm-interface", "import app.generation.llm_interface"),
    # Provider package imported on its own (no app.acwm import beforehand).
    ("mock-provider", "import app.generation.providers.mock"),
    # Package ``__init__`` pulls in every stage plus the pipeline.
    ("acwm-package", "import app.acwm"),
    ("acwm-pipeline", "import app.acwm.pipeline"),
    # The contract schema imports ``app.generation.llm_interface``.
    ("acwm-schema", "from app.acwm.schemas import Answer"),
    # End-to-end smoke: backend first, then a fully constructed pipeline.
    (
        "backend-then-pipeline",
        "import app.backend.main\n"
        "from app.utils.config import get_settings\n"
        "from app.acwm.pipeline import ACWMPipeline\n"
        "pipeline = ACWMPipeline(get_settings())\n"
        "assert pipeline.provider.name == 'mock'\n",
    ),
]


def _run_fresh_interpreter(code: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter rooted at the repository."""
    env = os.environ.copy()
    env["LLM_PROVIDER"] = "mock"  # never touch a real provider
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    "case_id,code", ENTRY_ORDERS, ids=[case[0] for case in ENTRY_ORDERS]
)
def test_fresh_interpreter_import_order(case_id: str, code: str):
    completed = _run_fresh_interpreter(code)

    details = (
        "\n  case: {0}\n  code: {1!r}\n  returncode: {2}\n"
        "  stdout:\n{3}\n  stderr:\n{4}"
    ).format(
        case_id,
        code,
        completed.returncode,
        completed.stdout,
        completed.stderr,
    )

    assert completed.returncode == 0, "fresh-interpreter import failed" + details
    assert "Traceback" not in completed.stderr, "traceback leaked to stderr" + details
    assert "Error" not in completed.stderr, "error text leaked to stderr" + details
