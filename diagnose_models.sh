#!/usr/bin/env bash
# Diagnose model + cache usage for vLLM + RAG (embeddings/reranker)
# Usage:
#   cd /workspace/app/rag-app
#   chmod +x diagnose_models.sh
#   ./diagnose_models.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="$ROOT"
ENV_FILE="$APP/.env"
VENV="$APP/.venv"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "❌ Missing $ENV_FILE"
  exit 1
fi

# Load .env into current shell
set -a; source "$ENV_FILE"; set +a

echo "=== ENV SNAPSHOT ==="
echo "API_PORT=${API_PORT:-}"
echo "VLLM_MODEL=${VLLM_MODEL:-}"
echo "VLLM_URL=${VLLM_URL:-}"
echo "VLLM_PORT=${VLLM_PORT:-}"
echo "VLLM_ARGS=${VLLM_ARGS:-}"
echo "EMBED_MODEL=${EMBED_MODEL:-}"
echo "RERANK_MODEL=${RERANK_MODEL:-}"
echo "EMBED_DEVICE=${EMBED_DEVICE:-}"
echo "RERANK_DEVICE=${RERANK_DEVICE:-}"
echo "HF_HOME=${HF_HOME:-~/.cache/huggingface}"
echo

# ---------- vLLM ----------
echo "=== vLLM STATUS ==="
BASE_URL="${VLLM_URL:-}"
if [[ -z "$BASE_URL" ]]; then
  host="${VLLM_HOST:-127.0.0.1}"
  port="${VLLM_PORT:-8010}"
  BASE_URL="http://${host}:${port}/v1/chat/completions"
fi
HEALTH="${BASE_URL%/v1/chat/completions}/v1/models"

echo "Health endpoint: $HEALTH"
if curl -sf --max-time 3 "$HEALTH" >/dev/null; then
  echo "✅ vLLM reachable"
  echo "- Reported models:"
  curl -s "$HEALTH" | sed 's/"/\\"/g' | sed 's/^/    /'
else
  echo "⚠️  vLLM not responding (may be starting or OOM). Check logs:"
fi

# Where did vLLM load from?
VLLM_LOG="$APP/logs/vllm.log"
if [[ -f "$VLLM_LOG" ]]; then
  echo "- Recent vLLM log hints (paths/loading):"
  grep -iE "loading|download|cache|model|weights|checkpoint|Using" "$VLLM_LOG" | tail -n 20 | sed 's/^/    /' || true
else
  echo "- No vLLM log found at $VLLM_LOG"
fi
echo

# ---------- Embedding / Reranker ----------
echo "=== EMBEDDING / RERANKER RESOLVE ==="
source "$VENV/bin/activate"

python - <<'PY'
import os, sys, json, pathlib
from huggingface_hub import snapshot_download

def resolve_model(label, val):
    print(f"{label}: {val}")
    if not val:
        print("  ⚠️  Not set"); return
    p = pathlib.Path(val)
    if p.exists():
        print(f"  ✅ Using local path: {p}")
        # show a couple of files to confirm it's a real model folder
        try:
            files = sorted([str(x) for x in p.rglob("*") if x.is_file()])[:5]
            for f in files:
                print(f"     - {f}")
        except Exception:
            pass
        return
    # If not a path, try resolving from HF cache without downloading
    try:
        resolved = snapshot_download(repo_id=val, local_files_only=True)
        print(f"  ✅ Found in HF cache: {resolved}")
    except Exception as e:
        print(f"  ❌ Not found locally: {e}")

em = os.getenv("EMBED_MODEL", "")
rr = os.getenv("RERANK_MODEL", "")
hf = os.getenv("HF_HOME", "~/.cache/huggingface")
print(f"HF_HOME: {hf}")
resolve_model("EMBED_MODEL", em)
resolve_model("RERANK_MODEL", rr)
PY
echo

# ---------- Disk usage ----------
echo "=== DISK USAGE (TOP LEVEL) ==="
for d in /workspace/models /workspace/models_cache /workspace/.cache /workspace/app /workspace; do
  [[ -d "$d" ]] || continue
  echo "--- $d ---"
  du -h --max-depth=1 "$d" 2>/dev/null | sort -h | tail -n +1
  echo
done

# ---------- Suggestions ----------
echo "=== SUGGESTED CLEANUPS (read-only hints) ==="
echo "- If /workspace/rag-app exists (duplicate project), remove it: rm -rf /workspace/rag-app"
echo "- Keep only the two local models you actually use under /workspace/models:"
echo "    /workspace/models/bge-base-en-v1.5"
echo "    /workspace/models/bge-reranker-v2-m3"
echo "  Remove other folders in /workspace/models if present."
echo "- Under /workspace/models_cache, keep only the active vLLM model folder (see vLLM log hints above)."
echo "- You can prune HF caches if models are persisted locally:"
echo "    rm -rf /workspace/.cache/huggingface/* /workspace/.cache/torch/*"
echo
echo "Done."

