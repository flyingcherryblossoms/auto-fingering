#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ -x "$ROOT_DIR/.venv/bin/python3" ]]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python3"
elif [[ -x "/root/venv-314/bin/python3" ]]; then
  PYTHON_BIN="/root/venv-314/bin/python3"
fi

MODEL_DIR="${FINGERING_MODEL_DIR:-$ROOT_DIR/models/local-service}"
CACHE_DIR="${FINGERING_CACHE_DIR:-$ROOT_DIR/uploaded-scores/.fingering-cache}"
WEB_PORT="${WEB_PORT:-4173}"

if [[ ! -f "$MODEL_DIR/manifest.json" ]]; then
  echo "Weights not found in $MODEL_DIR, downloading from HuggingFace..."
  "$PYTHON_BIN" scripts/fingering/download_weights.py --target-dir "$MODEL_DIR"
fi

echo "Starting LAN preview server on :$WEB_PORT (on-demand fingering inference, cache: $CACHE_DIR)"
FINGERING_ENABLED=1 \
FINGERING_PYTHON="$PYTHON_BIN" \
FINGERING_MODEL_DIR="$MODEL_DIR" \
FINGERING_CACHE_DIR="$CACHE_DIR" \
  npm run preview -- --host 0.0.0.0 --port "$WEB_PORT"
