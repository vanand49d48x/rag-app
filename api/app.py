# /workspace/app/rag-app/api/app.py
# --- Load configuration first ---
from dotenv import load_dotenv
load_dotenv("/workspace/app/rag-app/.env")

import os, time, requests
from typing import List
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue, SearchParams
from sentence_transformers import SentenceTransformer, CrossEncoder

# App + CORS
app = FastAPI(title="RAG Search API", version="0.6.0")
origins_raw = os.getenv("CORS_ORIGINS")
if origins_raw:
    allow_origins = ["*"] if origins_raw.strip() == "*" else [o.strip() for o in origins_raw.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["*"],
        max_age=3600,
    )

# Env / configuration
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION = os.getenv("QDRANT_COLLECTION") or "company_docs"
ORG_ID_DEFAULT = os.getenv("ORG_ID_DEFAULT", "demo")

# LLM (vLLM)
VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8010/v1/chat/completions")
VLLM_MODEL = os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
MAX_TOKENS_ENV = int(os.getenv("MAX_TOKENS", "180"))

# Search defaults
K_ENV = int(os.getenv("K", "160"))
EF_ENV = int(os.getenv("EF", "192"))
RERANK_K_ENV = int(os.getenv("RERANK_K", "8"))
MIN_RERANK_ENV = float(os.getenv("MIN_RERANK", "0.05"))
DEDUP_ENV = os.getenv("DEDUP", "true").lower() == "true"
ANSWER_DEFAULT = os.getenv("ANSWER_DEFAULT", "true").lower() == "true"

# Clients / models
CLIENT = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, prefer_grpc=False, timeout=30.0)
EMBED = SentenceTransformer(os.getenv("EMBED_MODEL", "/models/bge-base-en-v1.5"), device=os.getenv("EMBED_DEVICE","cpu"))
RERANK = CrossEncoder(os.getenv("RERANK_MODEL", "/models/bge-reranker-v2-m3"), device=os.getenv("RERANK_DEVICE","cpu"))

# Schemas
class Hit(BaseModel):
    rerank_score: float
    vec_score: float
    text: str
    source_title: str
    section_title: str
    source_url: str | None = None
    citation: str | None = None
    chunk_index: int

class AskResponse(BaseModel):
    query: str
    latency_ms: int
    hits: List[Hit]
    answer: str | None = None

# Utilities
def _llm_answer(query: str, hits: List[Hit], max_tokens: int = MAX_TOKENS_ENV) -> str:
    # Build a context with indexed snippets: [1] text...
    context = "\n\n".join(f"[{i+1}] {h.text}" for i, h in enumerate(hits))
    system = (
        "You are a concise assistant. Answer the user using ONLY the provided context. "
        "Cite sources using [n] where n matches the snippet index. Do not invent citations."
    )
    prompt = f"Context:\n{context}\n\nUser question: {query}\n\nAnswer with citations like [1], [2]."

    try:
        r = requests.post(
            VLLM_URL,
            json={
                "model": VLLM_MODEL,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                "max_tokens": max_tokens,
                "stream": False,
            },
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return None

def search_and_rerank(query: str, org_id: str, k: int, rerank_k: int):
    t0 = time.time()
    # Embed query
    qvec = EMBED.encode([query])[0].tolist()

    # Filter by org_id
    flt = Filter(
        must=[FieldCondition(key="org_id", match=MatchValue(value=org_id))]
    )

    results = CLIENT.search(
        collection_name=COLLECTION,
        query_vector=qvec,
        limit=k,
        query_filter=flt,
        search_params=SearchParams(hnsw_ef=EF_ENV),
        with_payload=True,
        with_vectors=False,
    )

    # Prepare pairs for CrossEncoder
    pairs = [(query, r.payload.get("text","")) for r in results]
    scores = RERANK.predict(pairs).tolist() if pairs else []
    # Attach scores and sort
    rescored = []
    for r, s in zip(results, scores):
        rescored.append({
            "rerank_score": float(s),
            "vec_score": float(r.score or 0.0),
            "payload": r.payload,
        })
    rescored.sort(key=lambda x: x["rerank_score"], reverse=True)

    # Select top rerank_k
    top = rescored[:rerank_k]
    # Build Hit list with citations & source_url
    hits: List[Hit] = []
    for i, t in enumerate(top, start=1):
        p = t["payload"] or {}
        hits.append(Hit(
            rerank_score=t["rerank_score"],
            vec_score=t["vec_score"],
            text=p.get("text",""),
            source_title=p.get("source_title",""),
            section_title=p.get("section_title",""),
            source_url=p.get("source_url"),
            citation=(f"[{i}]({p['source_url']})" if p.get("source_url") else f"[{i}]"),
            chunk_index=int(p.get("chunk_index", 0)),
        ))

    latency_ms = int((time.time() - t0) * 1000)
    return hits, latency_ms

# Health
@app.get("/healthz")
def healthz():
    return {"ok": True}

@app.get("/readyz")
def readyz():
    # crude probes
    try:
        CLIENT.get_collections()
        qdrant_ok = True
    except Exception:
        qdrant_ok = False
    # check LLM
    try:
        requests.get(VLLM_URL.replace("/chat/completions","/models"), timeout=5)
        vllm_ok = True
    except Exception:
        vllm_ok = False
    return {"ok": qdrant_ok and vllm_ok, "qdrant": qdrant_ok, "vllm": vllm_ok}

# Main search endpoint with citations
@app.get("/ask", response_model=AskResponse)
def ask(
    q: str = Query(..., description="User question"),
    org_id: str = Query(ORG_ID_DEFAULT, description="Organization ID"),
    k: int = Query(K_ENV, ge=20, le=300, description="Initial vector hits"),
    rerank_k: int = Query(RERANK_K_ENV, ge=1, le=30, description="Top reranked to return"),
    min_rerank: float = Query(MIN_RERANK_ENV, ge=-1.0, le=1.0, description="Min cross-encoder score to keep"),
    answer: bool = Query(ANSWER_DEFAULT, description="Synthesize an LLM answer"),
    max_tokens: int = Query(MAX_TOKENS_ENV, ge=50, le=600),
):
    hits, latency = search_and_rerank(q, org_id, k, rerank_k)

    # filter by min_rerank if desired
    if min_rerank is not None:
        hits = [h for h in hits if h.rerank_score >= min_rerank]

    # Build answer with citation indices matching hits order
    final_answer = None
    if answer and hits:
        final_answer = _llm_answer(q, hits, max_tokens=max_tokens)

    return AskResponse(
        query=q,
        latency_ms=latency,
        hits=hits,
        answer=final_answer,
    )

