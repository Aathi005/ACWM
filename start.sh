#!/usr/bin/env bash
set -euo pipefail

BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${PORT:-7860}"

echo "Starting ACWM FastAPI backend on 127.0.0.1:${BACKEND_PORT}..."
python -m uvicorn app.backend.main:app \
    --host 127.0.0.1 \
    --port "${BACKEND_PORT}" \
    --log-level info &
BACKEND_PID=$!

cleanup() {
    kill "${BACKEND_PID}" 2>/dev/null || true
}
trap cleanup EXIT TERM INT

# Wait until FastAPI responds (up to ~60s) before starting Streamlit
python - <<EOF
import sys, time, urllib.request
url = "http://127.0.0.1:${BACKEND_PORT}/openapi.json"
for _ in range(60):
    try:
        with urllib.request.urlopen(url, timeout=2):
            print("Backend is ready.")
            sys.exit(0)
    except Exception:
        time.sleep(1)
print("ERROR: Backend did not start in time.", file=sys.stderr)
sys.exit(1)
EOF

echo "Starting ACWM Streamlit dashboard on 0.0.0.0:${FRONTEND_PORT}..."
python -m streamlit run app/frontend/dashboard.py \
    --server.port "${FRONTEND_PORT}" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.fileWatcherType none \
    --server.enableCORS false \
    --server.enableXsrfProtection false