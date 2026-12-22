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
from app.frontend.components.theme import inject_theme  # noqa: E402

#: Directory holding the page scripts passed to ``st.navigation``.
PAGES_DIR = Path(__file__).resolve().parent / "pages"

#: Script filename opened by default when the dashboard loads.
DEFAULT_PAGE = "ask.py"

#: (script filename, navigation title, URL path, icon) in display order.
PAGE_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    ("ask.py", "Ask", "ask", ":material/forum:"),
    ("overview.py", "Overview", "overview", ":material/dashboard:"),
    ("documents.py", "Documents", "documents", ":material/description:"),
    ("inspection.py", "Inspection", "inspection", ":material/manage_search:"),
    ("baselines.py", "Baselines", "baselines", ":material/bar_chart:"),
    ("evaluation.py", "Evaluation", "evaluation", ":material/science:"),
    ("about.py", "About", "about", ":material/info:"),
    ("settings.py", "Settings", "settings", ":material/settings:"),
)


def _build_pages() -> List[Any]:
    """Create the ``st.Page`` entries for the dashboard views."""
    pages: List[Any] = []
    for filename, title, url_path, icon in PAGE_SPECS:
        pages.append(
            st.Page(
                str(PAGES_DIR / filename),
                title=title,
                url_path=url_path,
                icon=icon,
                default=(filename == DEFAULT_PAGE),
            )
        )
    return pages


def main() -> None:
    """Configure the page, render the sidebar, then run the selected view."""
    st.set_page_config(
        page_title="ACWM",
        page_icon=":material/monitoring:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    st.sidebar.markdown("### ACWM")
    st.sidebar.caption(
        "Adaptive Context-Window Manager — ask questions, inspect the pipeline "
        "and compare methods."
    )

    client = get_client()
    try:
        with st.sidebar:
            render_backend_status(client)
    finally:
        client.close()

    st.sidebar.divider()
    st.sidebar.caption("Local research dashboard · live retrieval & benchmarks")

    navigation = st.navigation(_build_pages(), position="sidebar")
    navigation.run()


if __name__ == "__main__":
    main()
