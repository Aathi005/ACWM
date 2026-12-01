"""Minimal Phase 1 ACWM Streamlit dashboard stub.

No backend calls, no documents, no measured results, no invented evidence.
This is not a full dashboard; it only provides an importable entry point.
"""

import os

import streamlit as st

# Keep LLM usage on the mock provider. No backend is imported in this stub.
os.environ.setdefault("LLM_PROVIDER", "mock")


def main() -> None:
    """Render the minimal Phase 1 ACWM dashboard stub."""
    st.set_page_config(page_title="ACWM", page_icon="📄", layout="wide")
    st.title("ACWM")
    st.info("Phase 1 stub: no documents or measured results yet.")
    st.write("Adaptive Context Window Management. Backend wiring is not implemented in this phase.")


if __name__ == "__main__":
    main()
