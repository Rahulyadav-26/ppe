#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "Virtual environment not found at .venv/. Run: python3 -m venv .venv && pip install -r requirements-streamlit.txt"
  exit 1
fi

echo "Starting FastAPI Command Center on http://localhost:8000 ..."
"$PYTHON_BIN" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 &
API_PID=$!

echo "Starting Streamlit Dashboard on http://localhost:8501 ..."
"$PYTHON_BIN" -m streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true &
ST_PID=$!

trap 'echo "Stopping servers..."; kill $API_PID $ST_PID 2>/dev/null || true' EXIT INT TERM
wait
