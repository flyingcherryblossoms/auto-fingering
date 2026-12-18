#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$ROOT_DIR/.venv-fingering/bin/python3" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv-fingering/bin/python3"
  elif [[ -x "$ROOT_DIR/.venv/bin/python3" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python3"
  elif [[ -x "/root/venv-314/bin/python3" ]]; then
    PYTHON_BIN="/root/venv-314/bin/python3"
  else
    PYTHON_BIN="python3"
  fi
fi

MODEL_DIR="${FINGERING_MODEL_DIR:-$ROOT_DIR/models/local-service}"
CACHE_DIR="${FINGERING_CACHE_DIR:-$ROOT_DIR/uploaded-scores/.fingering-cache}"
WEB_PORT="${WEB_PORT:-4173}"

if [[ ! -f "$MODEL_DIR/manifest.json" && ! -f "$MODEL_DIR/onnx/manifest.json" ]]; then
  echo "Weights not found in $MODEL_DIR, downloading lightweight ONNX bundle from GitHub Releases..."
  "$PYTHON_BIN" scripts/fingering/download_weights.py --target-dir "$MODEL_DIR"
fi

# Auto-export lightweight ONNX bundle once when PyTorch + onnx are available and ONNX weights are missing
if [[ -f "$MODEL_DIR/manifest.json" && ! -f "$MODEL_DIR/onnx/manifest.json" ]]; then
  if "$PYTHON_BIN" -c "import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) is not None for m in ('torch', 'onnx', 'onnxruntime')) else 1)" 2>/dev/null; then
    echo "Exporting lightweight ONNX weights to $MODEL_DIR/onnx (one-time setup)..."
    "$PYTHON_BIN" scripts/fingering/export_onnx.py --model-dir "$MODEL_DIR"
  fi
fi

echo "Starting LAN preview server on :$WEB_PORT (on-demand fingering inference, cache: $CACHE_DIR)"
FINGERING_ENABLED=1 \
FINGERING_PYTHON="$PYTHON_BIN" \
FINGERING_MODEL_DIR="$MODEL_DIR" \
FINGERING_CACHE_DIR="$CACHE_DIR" \
FINGERING_BACKEND="${FINGERING_BACKEND:-auto}" \
FINGERING_ORT_PROVIDER="${FINGERING_ORT_PROVIDER:-auto}" \
  npm run preview -- --host 0.0.0.0 --port "$WEB_PORT"
