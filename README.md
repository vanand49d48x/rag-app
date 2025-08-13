# RAG Search API

Production-ready Retrieval-Augmented Generation API for single GPU machines (e.g., RunPod L4).

## Features
- Qdrant (Cloud) for vector storage
- SentenceTransformers for embeddings
- Cross-encoder reranker
- vLLM for answer synthesis (OpenAI-compatible API)
- FastAPI endpoints: `/healthz`, `/readyz`, `/ask`
- Google Drive connector for ingestion
- All assets (models, caches, logs, state) live under this repo for portability

## Directory Structure
- `api/`: FastAPI app, Gunicorn config, Dockerfile
- `ingestors/`: Ingestors for Google Drive, chunking, Qdrant
- `models/`: Model folders (embeddings, reranker, LLM)
- `storage/`: Persistent data (embeddings, reranker, vLLM cache, Hugging Face cache, ingest state)
- `logs/`: Runtime logs
- `creds/`: Service account JSON for Google Drive
- `pids/`: PID files
- `ingest_state/`: Ingestion state files
- Scripts: `manage.sh`, `diagnose_models.sh`, `ingest.py`, `requirements.txt`, `.env`

## Requirements
- Linux (RunPod or any VM with CUDA)
- Python 3.11+
- A GPU (L4/24GB recommended)
- Qdrant Cloud endpoint + API key

## Setup
```bash
cd /workspace/app/rag-app
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration
Copy the template below into `.env` and fill in your Qdrant and model values:
```env
QDRANT_URL=https://<your-id>.<region>.gcp.cloud.qdrant.io
QDRANT_API_KEY=<YOUR_QDRANT_API_KEY>
QDRANT_COLLECTION=company_docs
ORG_ID_DEFAULT=demo
VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct
VLLM_PORT=8010
VLLM_ARGS=--dtype auto --tensor-parallel-size 1 --max-model-len 2048 --gpu-memory-utilization 0.75 --kv-cache-dtype fp8 --trust-remote-code --download-dir /workspace/app/rag-app/storage/vllm_cache
VLLM_URL=http://127.0.0.1:8010/v1/chat/completions
MAX_TOKENS=180
EMBED_MODEL=/workspace/app/rag-app/storage/embeddings/bge-base-en-v1.5
RERANK_MODEL=/workspace/app/rag-app/storage/reranker/bge-reranker-v2-m3
EMBED_DEVICE=cpu
RERANK_DEVICE=cpu
API_PORT=8000
CORS_ORIGINS=*
ANSWER_DEFAULT=true
ENABLE_GDRIVE=true
GDRIVE_SERVICE_ACCOUNT_JSON=/workspace/app/rag-app/creds/gdrive-sa.json
GDRIVE_MIME_ALLOW=application/vnd.google-apps.document,application/pdf,text/plain,text/markdown,application/vnd.openxmlformats-officedocument.wordprocessingml.document
INGEST_STATE_DIR=/workspace/app/rag-app/storage/ingest_state
CHUNK_SIZE=900
CHUNK_OVERLAP=150
HF_HOME=/workspace/app/rag-app/storage/hf_cache
```

## Model Download
Place pre-downloaded model folders in `storage/embeddings/` and `storage/reranker/`, or use the provided Python snippet in the README to download from Hugging Face.

## Usage
- Start services: `./manage.sh start`
- Check status: `./manage.sh status`
- View logs: `./manage.sh logs`
- Ingest Google Drive: `python ingest.py`
- Health checks: `curl -s http://127.0.0.1:8000/healthz`
- Query: `curl -s --get "http://127.0.0.1:8000/ask" --data-urlencode 'q=Generate invoice template requirements'`

## Security
- `.env` and `creds/` are gitignored
- Never commit API keys or service account JSON
- Restrict CORS in production

## Roadmap
- Add Slack/Notion connectors
- Add API key/JWT auth for `/ask`
- Add per-org ACLs
- Add streaming endpoint
- Batch upserts and multi-threaded ingestion
