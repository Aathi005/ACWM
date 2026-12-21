from __future__ import annotations

import html
import os
import runpy
import sys
import threading
import time
import urllib.request
from typing import Any, Dict, Tuple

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

# Call once here so the loading cycle can render before dashboard.py runs
# and the sidebar opens expanded on first load.
st.set_page_config(
    page_title="ACWM — Adaptive Context-Window Manager",
    layout="wide",
    initial_sidebar_state="expanded",
)

BACKEND_HEALTH_URL = "http://127.0.0.1:8000/openapi.json"
BOOT_TIMEOUT_SECONDS = 90.0
# Minimum splash duration on first tab open (set to 0.0 for cold starts only).
MIN_SPLASH_SECONDS = 1.2

_BOOT_STAGES = (
    "Initializing FastAPI engine",
    "Mounting FAISS vector index",
    "Warming up all-MiniLM-L6-v2 embeddings",
    "Checking LLM provider config",
    "Loading ACWM workspace",
)

_LOADER_TEMPLATE = """<style>
.acwm-boot-overlay {
position: fixed;
inset: 0;
z-index: 999999;
display: flex;
flex-direction: column;
align-items: center;
justify-content: center;
gap: 1.05rem;
background: radial-gradient(circle at 50% 42%, rgba(34, 211, 238, 0.08), transparent 46%), #040405;
color: #E8E9EE;
font-family: "Segoe UI", system-ui, sans-serif;
padding: 1.5rem;
}
.acwm-boot-ring {
position: relative;
width: 92px;
height: 92px;
display: flex;
align-items: center;
justify-content: center;
}
.acwm-boot-outer,
.acwm-boot-inner {
position: absolute;
border-radius: 999px;
}
.acwm-boot-outer {
inset: 0;
border: 3px solid #26282F;
border-top-color: #22D3EE;
border-right-color: rgba(34, 211, 238, 0.35);
box-shadow: 0 0 24px rgba(34, 211, 238, 0.25);
animation: acwm-spin 1.05s linear infinite;
}
.acwm-boot-inner {
inset: 14px;
border: 2.5px solid transparent;
border-bottom-color: #FACC15;
border-left-color: rgba(250, 204, 21, 0.35);
animation: acwm-spin-rev 1.55s linear infinite;
}
.acwm-boot-mark {
font-family: "Cascadia Code", Consolas, monospace;
font-size: 0.72rem;
font-weight: 700;
letter-spacing: 0.14em;
color: #E8E9EE;
}
.acwm-boot-title {
font-size: 1rem;
font-weight: 700;
letter-spacing: 0.02em;
color: #E8E9EE;
}
.acwm-boot-status {
font-family: "Cascadia Code", Consolas, monospace;
font-size: 0.8rem;
color: #22D3EE;
min-height: 1.2rem;
text-align: center;
}
.acwm-boot-track {
width: min(320px, 82vw);
height: 6px;
border-radius: 999px;
background: #16171C;
border: 1px solid #26282F;
overflow: hidden;
}
.acwm-boot-fill {
height: 100%;
width: __PCT__%;
border-radius: 999px;
background: linear-gradient(90deg, #06B6D4, #22D3EE, #FACC15, #22D3EE);
background-size: 200% 100%;
animation: acwm-shimmer 1.6s linear infinite;
}
.acwm-boot-meta {
font-family: "Cascadia Code", Consolas, monospace;
font-size: 0.72rem;
color: #8C919D;
}
@keyframes acwm-spin {
to { transform: rotate(360deg); }
}
@keyframes acwm-spin-rev {
to { transform: rotate(-360deg); }
}
@keyframes acwm-shimmer {
from { background-position: 200% 0; }
to { background-position: -200% 0; }
}
@media (prefers-reduced-motion: reduce) {
.acwm-boot-outer,
.acwm-boot-inner,
.acwm-boot-fill {
animation: none;
}
}
</style>
<div class="acwm-boot-overlay" role="status" aria-live="polite">
<div class="acwm-boot-ring">
<div class="acwm-boot-outer"></div>
<div class="acwm-boot-inner"></div>
<span class="acwm-boot-mark">ACWM</span>
</div>
<div class="acwm-boot-title">Adaptive Context-Window Manager</div>
<div class="acwm-boot-status">__STATUS__</div>
<div class="acwm-boot-track"><div class="acwm-boot-fill"></div></div>
<div class="acwm-boot-meta">__META__</div>
</div>"""


def _build_loader_html(status_text: str, elapsed_sec: int, progress_pct: int) -> str:
    safe_status = html.escape(status_text)
    meta = f"{progress_pct}% · {elapsed_sec}s elapsed"
    return (
        _LOADER_TEMPLATE.replace("__STATUS__", safe_status)
        .replace("__PCT__", str(progress_pct))
        .replace("__META__", html.escape(meta))
    )


class _NoSignalServer(uvicorn.Server):
    """Run Uvicorn inside a background thread without installing signal handlers."""

    def install_signal_handlers(self) -> None:
        pass


def _backend_ready(url: str = BACKEND_HEALTH_URL) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1):
            return True
    except Exception:
        return False


@st.cache_resource(show_spinner=False)
def _start_backend_thread() -> Dict[str, Any]:
    state: Dict[str, Any] = {"error": None}
    if _backend_ready():
        return state

    def _run() -> None:
        try:
            config = uvicorn.Config(
                "app.backend.main:app",
                host="127.0.0.1",
                port=8000,
                log_level="warning",
            )
            server = _NoSignalServer(config)
            server.run()
        except (Exception, SystemExit) as exc:
            state["error"] = f"{type(exc).__name__}: {exc}"

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return state


@st.cache_resource(show_spinner=False)
def _get_page_config_guard() -> threading.local:
    """Suppress dashboard.py's duplicate st.set_page_config on the current thread only."""
    local = threading.local()
    real_fn = st.set_page_config

    def _guarded(*args: Any, **kwargs: Any) -> Any:
        if getattr(local, "suppress", False):
            return None
        return real_fn(*args, **kwargs)

    st.set_page_config = _guarded  # type: ignore[assignment]
    return local


def _wait_for_backend(
    backend_state: Dict[str, Any],
    timeout_sec: float = BOOT_TIMEOUT_SECONDS,
    min_splash_sec: float = MIN_SPLASH_SECONDS,
) -> bool:
    loader = st.empty()
    start = time.monotonic()
    last_key: Tuple[str, int, int] = ("", -1, -1)

    while True:
        elapsed = time.monotonic() - start
        if backend_state.get("error"):
            loader.empty()
            return False

        ready = _backend_ready()
        if ready and elapsed >= min_splash_sec:
            loader.empty()
            return True
        if not ready and elapsed >= timeout_sec:
            loader.empty()
            return False

        elapsed_sec = int(elapsed)
        if ready:
            progress_pct = 100 if elapsed >= 0.6 else 72
            status_text = (
                "Ready — launching dashboard"
                if elapsed >= 0.6
                else "Connecting to ACWM workspace"
            )
        else:
            phase_idx = int(elapsed // 2.5) % len(_BOOT_STAGES)
            progress_pct = min(94, int(12 + (elapsed / 25.0) * 82))
            status_text = _BOOT_STAGES[phase_idx]

        key = (status_text, elapsed_sec, progress_pct)
        if key != last_key:
            loader.markdown(
                _build_loader_html(status_text, elapsed_sec, progress_pct),
                unsafe_allow_html=True,
            )
            last_key = key

        time.sleep(0.2)


backend_state = _start_backend_thread()

if not st.session_state.get("acwm_splash_shown", False):
    min_splash = 0.0 if backend_state.get("error") else MIN_SPLASH_SECONDS
    ok = _wait_for_backend(backend_state, min_splash_sec=min_splash)
    st.session_state["acwm_splash_shown"] = ok
else:
    ok = _backend_ready() or _wait_for_backend(backend_state, min_splash_sec=0.0)

if not ok:
    detail = backend_state.get("error")
    if detail:
        st.error(f"ACWM FastAPI backend failed to start: {detail}")
    else:
        st.error(
            "ACWM FastAPI backend failed to start inside the container within 90s. "
            "Check Manage app logs."
        )
    st.stop()

_page_cfg_guard = _get_page_config_guard()
_page_cfg_guard.suppress = True
try:
    runpy.run_path(
        os.path.join(PROJECT_ROOT, "app", "frontend", "dashboard.py"),
        run_name="__main__",
    )
finally:
    _page_cfg_guard.suppress = False
