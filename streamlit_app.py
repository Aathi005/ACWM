import os
import runpy
import sys
import threading
import time
import urllib.request

import streamlit as st
import uvicorn

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Forward Streamlit Community Cloud secrets into environment variables for FastAPI/config
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key, str(value))
except Exception:
    pass

os.environ.setdefault("BACKEND_URL", "http://127.0.0.1:8000")


class _NoSignalServer(uvicorn.Server):
    """Run Uvicorn inside a background thread without installing signal handlers."""

    def install_signal_handlers(self):
        pass


def _backend_ready(url: str = "http://127.0.0.1:8000/openapi.json") -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1):
            return True
    except Exception:
        return False


@st.cache_resource(show_spinner=False)
def _ensure_backend_started() -> bool:
    if _backend_ready():
        return True

    config = uvicorn.Config(
        "app.backend.main:app",
        host="127.0.0.1",
        port=8000,
        log_level="warning",
    )
    server = _NoSignalServer(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(90):
        if _backend_ready():
            return True
        time.sleep(1)
    return False


if not _ensure_backend_started():
    st.error("ACWM FastAPI backend failed to start inside the container. Check Manage app logs.")
    st.stop()

runpy.run_path(
    os.path.join(PROJECT_ROOT, "app", "frontend", "dashboard.py"),
    run_name="__main__",
)