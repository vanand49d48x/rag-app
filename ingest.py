# /workspace/app/rag-app/ingest.py
from pathlib import Path
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")  # load env FIRST

import os
from typing import List, Dict, Any
from uuid import uuid5, NAMESPACE_URL

from ingestors.base import load_embedder
from ingestors.qdrant_io import ensure_collection, upsert_points
from ingestors.gdrive_ingestor import GoogleDriveIngestor

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
ORG_ID_DEFAULT = os.getenv("ORG_ID_DEFAULT", "demo")

def build_points(org_id: str, doc_id: str, chunks: List[str], vecs, meta: Dict[str,Any]):
    points = []
    for i, (text, vec) in enumerate(zip(chunks, vecs)):
        # Deterministic UUID based on org/source/doc/chunk
        name = f"{org_id}/gdrive/{doc_id}/{i}"
        pid = str(uuid5(NAMESPACE_URL, name))
        payload = {
            "org_id": org_id,
            "source": "gdrive",
            "source_title": meta.get("title",""),
            "section_title": meta.get("path",""),
            "source_url": meta.get("source_url",""),   # <— add URL
            "chunk_index": i,
            "mime": meta.get("mime",""),
            "text": text,
            "modified_ts": meta.get("modified_ts", 0),
            "permissions": meta.get("permissions", {}),
        }
        points.append({"id": pid, "vector": vec, "payload": payload})
    return points

def run_gdrive(org_id: str):
    ing = GoogleDriveIngestor(org_id)
    state = ing._load_state()
    since = float(state.get("last_sync_ts", 0))

    embedder = load_embedder()
    ensure_collection(embedder.get_sentence_embedding_dimension())

    newest_ts = since
    batch = []
    batch_sz = 64

    for item in ing.stream_items(since_ts=since):
        chunks = ing.chunk(item["text"], CHUNK_SIZE, CHUNK_OVERLAP)
        if not chunks:
            continue
        vecs = embedder.encode(chunks, convert_to_numpy=True).tolist()
        points = build_points(org_id, item["id"], chunks, vecs, item)
        batch.extend(points)

        newest_ts = max(newest_ts, item["modified_ts"])

        if len(batch) >= batch_sz:
            upsert_points(batch); batch = []

    if batch:
        upsert_points(batch)

    if newest_ts > since:
        state["last_sync_ts"] = newest_ts
        ing._save_state(state)
        print(f"[gdrive] synced. last_sync_ts={newest_ts}")
    else:
        print("[gdrive] nothing new.")

if __name__ == "__main__":
    org = ORG_ID_DEFAULT
    if os.getenv("ENABLE_GDRIVE","false").lower() == "true":
        run_gdrive(org)
    else:
        print("ENABLE_GDRIVE is false; nothing to ingest.")




