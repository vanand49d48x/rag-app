#!/usr/bin/env bash
# Process manager for vLLM + FastAPI (no Docker)

set -euo pipefail

# -------- Paths --------
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"     # /workspace/app/rag-app
APP="$ROOT"
VENV="$APP/.venv"
ENV_FILE="$APP/.env"

LOGS="$APP/logs"
PIDS="$APP/pids"
mkdir -p "$LOGS" "$PIDS"

VLLM_LOG="$LOGS/vllm.log"
API_LOG="$LOGS/api.log"
VLLM_PID="$PIDS/vllm.pid"
API_PID="$PIDS/api.pid"

# -------- Env loading --------
ensure_env() {
  if [[ ! -f "$ENV_FILE" ]]; then
    echo "Missing $ENV_FILE"; exit 1
  fi
  set -a; source "$ENV_FILE"; set +a
}

# -------- vLLM --------
start_vllm() {
  ensure_env
  source "$VENV/bin/activate"

  : "${VLLM_MODEL:=Qwen/Qwen2.5-7B-Instruct}"
  : "${VLLM_HOST:=0.0.0.0}"
  : "${VLLM_PORT:=8010}"
  : "${VLLM_ARGS:=--dtype auto --tensor-parallel-size 1 --max-model-len 4096 --gpu-memory-utilization 0.85 --trust-remote-code --download-dir /workspace/models_cache}"
  : "${HF_HOME:=/workspace/.cache/hf}"
  : "${CUDA_VISIBLE_DEVICES:=0}"

  # Derive base URL & health if VLLM_URL not set
  if [[ -n "${VLLM_URL:-}" ]]; then
    BASE="${VLLM_URL%/v1/chat/completions}"
  else
    BASE="http://${VLLM_HOST}:${VLLM_PORT}"
    export VLLM_URL="${BASE}/v1/chat/completions"
  fi
  HEALTH="${BASE}/v1/models"

  if [[ -f "$VLLM_PID" ]] && ps -p "$(cat "$VLLM_PID")" &>/dev/null; then
    echo "vLLM already running (pid $(cat "$VLLM_PID"))"
    return 0
  fi

  echo "Starting vLLM on :${VLLM_PORT} (model: $VLLM_MODEL) ..."
  HF_HOME="$HF_HOME" CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
  nohup python -m vllm.entrypoints.openai.api_server \
    --host "$VLLM_HOST" \
    --port "$VLLM_PORT" \
    --model "$VLLM_MODEL" \
    $VLLM_ARGS \
    >"$VLLM_LOG" 2>&1 & echo $! > "$VLLM_PID"

  echo -n "Waiting for vLLM"
  for i in {1..90}; do
    sleep 2
    if curl -sf --max-time 2 "$HEALTH" >/dev/null; then
      echo " ready"
      return 0
    fi
    echo -n "."
    if ! ps -p "$(cat "$VLLM_PID" 2>/dev/null || echo 0)" &>/dev/null; then
      echo; echo "vLLM exited. Last 60 log lines:"; tail -n 60 "$VLLM_LOG" || true
      exit 1
    fi
  done
  echo; echo "Timed out waiting for vLLM. Tail:"; tail -n 80 "$VLLM_LOG" || true
  exit 1
}

# -------- API --------
start_api() {
  ensure_env
  source "$VENV/bin/activate"

  : "${API_PORT:=8000}"

  if [[ -f "$API_PID" ]] && ps -p "$(cat "$API_PID")" &>/dev/null; then
    echo "API already running (pid $(cat "$API_PID"))"
    return 0
  fi

  cd "$APP"
  # safe export even if PYTHONPATH was previously unset (fixes 'unbound variable')
  export PYTHONPATH="${APP}:${PYTHONPATH:-}"

  echo "Starting API on :${API_PORT} ..."
  nohup uvicorn api.app:app --host 0.0.0.0 --port "$API_PORT" \
    >"$API_LOG" 2>&1 & echo $! > "$API_PID"

  echo -n "Waiting for API"
  for i in {1..90}; do
    sleep 2
    if curl -sf --max-time 2 "http://127.0.0.1:${API_PORT}/healthz" >/dev/null; then
      echo " ready"
      return 0
    fi
    echo -n "."
    if ! ps -p "$(cat "$API_PID" 2>/dev/null || echo 0)" &>/dev/null; then
      echo; echo "API exited. Last 60 log lines:"; tail -n 60 "$API_LOG" || true
      exit 1
    fi
  done
  echo; echo "Timed out waiting for API. Tail:"; tail -n 80 "$API_LOG" || true
  exit 1
}

# -------- Stop / Status / Logs --------
stop_proc() {
  local pidfile="$1" name="$2"
  if [[ -f "$pidfile" ]]; then
    local pid; pid="$(cat "$pidfile" 2>/dev/null || echo '')"
    if [[ -n "$pid" ]] && ps -p "$pid" &>/dev/null; then
      echo "Stopping $name (pid $pid)..."
      kill "$pid" 2>/dev/null || true
      sleep 2
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pidfile"
  else
    echo "$name not running"
  fi
}

status() {
  for name in vllm api; do
    local pidfile="$PIDS/${name}.pid"
    if [[ -f "$pidfile" ]] && ps -p "$(cat "$pidfile")" &>/dev/null; then
      echo "$name: RUNNING (pid $(cat "$pidfile"))"
    else
      echo "$name: STOPPED"
    fi
  done
}

logs() {
  case "${1:-all}" in
    vllm) tail -F "$VLLM_LOG" ;;
    api)  tail -F "$API_LOG" ;;
    *)    tail -F "$VLLM_LOG" "$API_LOG" ;;
  esac
}

# -------- CLI --------
case "${1:-}" in
  start)   start_vllm; start_api ;;
  stop)    stop_proc "$API_PID" "API"; stop_proc "$VLLM_PID" "vLLM" ;;
  restart) "$0" stop; "$0" start ;;
  status)  status ;;
  logs)    logs "${2:-all}" ;;
  *) echo "Usage: $0 {start|stop|restart|status|logs [api|vllm]}"; exit 1 ;;
esac
