"""Phase-1 dashboard stub contract tests.

`app.frontend.dashboard` is importable; `main() -> None`; `if __name__ ==
"__main__"` guard; no top-level `st.set_page_config`; no backend import; `main`
not called on import; no streamlit runtime call is required by these tests
(we do NOT call `main`). `LLM_PROVIDER=mock`. Strict Python 3.9.6; no `X | Y`.
"""
from __future__ import annotations

import inspect

import app.frontend.dashboard as dashboard


def test_dashboard_module_importable():
    assert dashboard is not None
    assert dashboard.__name__ == "app.frontend.dashboard"


def test_main_callable_returns_none_annotation():
    assert callable(dashboard.main)
    assert inspect.isfunction(dashboard.main)
    # main() -> None
    sig = inspect.signature(dashboard.main)
    assert len(sig.parameters) == 0
    src = inspect.getsource(dashboard)
    assert "def main() -> None" in src


def test_main_not_called_on_import():
    """Importing the module does not invoke `main`."""
    src = inspect.getsource(dashboard)
    stripped = [ln.strip() for ln in src.splitlines()]
    # a bare top-level `main()` call would be a stripped line exactly "main()"
    # not under the `if __name__ == "__main__":` guard.
    call_indices = [i for i, s in enumerate(stripped) if s == "main()"]
    assert len(call_indices) == 1
    idx = call_indices[0]
    assert stripped[idx - 1] == 'if __name__ == "__main__":'
    assert 'if __name__ == "__main__":' in stripped
    # The line `def main() -> None` is not a call.
    assert any(s.startswith("def main()") for s in stripped)


def test_no_top_level_set_page_config():
    src = inspect.getsource(dashboard)
    before_def = src.split("def main", 1)[0]
    assert "st.set_page_config" not in before_def
    # `st.set_page_config` appears only inside `main`.
    assert "st.set_page_config" in src.split("def main", 1)[1]


def test_no_backend_import():
    src = inspect.getsource(dashboard)
    assert "app.backend" not in src
    assert "app.backend.main" not in src


def test_if_name_main_guard():
    src = inspect.getsource(dashboard)
    assert 'if __name__ == "__main__":' in src
