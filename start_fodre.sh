#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "  FODRE - AI Food Recognition & Culinary Assistant"
echo "============================================================"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] Python 3 not found. Please install Python 3.10-3.12 from https://www.python.org/downloads/"
  exit 1
fi

if [ ! -f ".venv/bin/streamlit" ]; then
  echo "[1/2] Creating virtual environment and installing dependencies..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

echo "[2/2] Starting Fodre at http://localhost:8501 ..."
.venv/bin/streamlit run app.py --server.port 8501
