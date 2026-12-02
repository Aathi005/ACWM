"""ACWM Streamlit dashboard entry point.

Run with ``python run.py frontend`` (or ``streamlit run app/frontend/dashboard.py``).
The dashboard only talks to the FastAPI server over HTTP; it never imports or
runs backend code.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Tuple

# Streamlit executes this file directly, so the project root may not be on the
# import path yet.  Register it before importing any ``app.*`` module.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.frontend.client import get_client  # noqa: E402
from app.frontend.components.status import render_backend_status  # noqa: E402

#: Directory holding the page scripts passed to ``st.navigation``.
PAGES_DIR = Path(__file__).resolve().parent / "pages"

#: (script filename, navigation title, URL path, icon) in display order.
PAGE_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    ("overview.py", "Overview", "overview", "📊"),
    ("documents.py", "Documents", "documents", "📄"),
    ("ask.py", "Ask", "ask", "💬"),
    ("inspection.py", "Inspection", "inspection", "🔍"),
    ("baselines.py", "Baselines", "baselines", "📈"),
    ("evaluation.py", "Evaluation", "evaluation", "🧪"),
    ("settings.py", "Settings", "settings", "⚙️"),
)


def _build_pages() -> List[Any]:
    """Create the ``st.Page`` entries for the seven dashboard views."""
    pages: List[Any] = []
    for filename, title, url_path, icon in PAGE_SPECS:
        pages.append(
            st.Page(
                str(PAGES_DIR / filename),
                title=title,
                url_path=url_path,
                icon=icon,
            )
        )
    return pages


def main() -> None:
    """Configure the page, render the sidebar, then run the selected view."""
    st.set_page_config(page_title="ACWM", page_icon="📄", layout="wide")

    st.sidebar.markdown("### ACWM")
    st.sidebar.caption("Adaptive Context Window Management")

    client = get_client()
    try:
        with st.sidebar:
            render_backend_status(client)
    finally:
        client.close()

    st.sidebar.divider()
    st.sidebar.caption("Phase 5 · documents, querying and pipeline inspection")

    navigation = st.navigation(_build_pages())
    navigation.run()


if __name__ == "__main__":
    main()
