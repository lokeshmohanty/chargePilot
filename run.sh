#!/usr/bin/env bash
# Helper script to set up NixOS library paths and run commands
# Usage: ./run.sh <command>
# Examples:
#   ./run.sh python generate_outputs.py
#   ./run.sh python -m pytest tests/ -v
#   ./run.sh uvicorn backend.main:app --port 8000
#   ./run.sh streamlit run app/streamlit_app.py --server.port 8501

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate venv
source .venv/bin/activate

# NixOS library paths
export LD_LIBRARY_PATH="/nix/store/ab3753m6i7isgvzphlar0a8xb84gl96i-gcc-15.2.0-lib/lib:/nix/store/8icpg7vrz95c6ap3mznmlmg7h0l2av1w-zlib-1.3.1/lib:${LD_LIBRARY_PATH:-}"

exec "$@"
