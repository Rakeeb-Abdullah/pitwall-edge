#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

BROKER="${BROKER:-localhost}"
PORT="${PORT:-8080}"
LLM_BACKEND="${LLM_BACKEND:-ollama}"
LLM_MODEL="${LLM_MODEL:-qwen2.5:3b}"

PIDS=()

cleanup() {
  echo ""
  echo "[DEMO] Shutting down PitWall-Edge services..."
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  echo "[DEMO] Stopped."
}
trap cleanup INT TERM EXIT

echo "[DEMO] Starting Edge MQTT Watchdog (broker=${BROKER})..."
"$PYTHON" edge/mqtt_node.py --broker "$BROKER" &
PIDS+=($!)

echo "[DEMO] Starting LLM Diagnostician (backend=${LLM_BACKEND}, model=${LLM_MODEL})..."
"$PYTHON" laptop/llm_node.py --broker "$BROKER" --backend "$LLM_BACKEND" --model "$LLM_MODEL" &
PIDS+=($!)

echo "[DEMO] Starting Pit-Wall Dashboard on http://127.0.0.1:${PORT} ..."
"$PYTHON" laptop/dashboard.py --broker "$BROKER" --port "$PORT" &
PIDS+=($!)

echo "[DEMO] All services running. Open http://127.0.0.1:${PORT} (Ctrl+C to stop)."
wait
