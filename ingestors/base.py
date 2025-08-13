import os, json, hashlib
from abc import ABC, abstractmethod
from typing import Iterable, Dict, Any, List
from sentence_transformers import SentenceTransformer

ORG_ID_DEFAULT = os.getenv("ORG_ID_DEFAULT", "demo")

class BaseIngestor(ABC):
    def __init__(self, org_id: str = ORG_ID_DEFAULT):
        self.org_id = org_id
        self.state_dir = os.getenv("INGEST_STATE_DIR", "/workspace/ingest_state")
        os.makedirs(self.state_dir, exist_ok=True)
        self.state_path = os.path.join(self.state_dir, f"{self.org_id}_{self.__class__.__name__}.json")

    def _load_state(self) -> Dict[str, Any]:
        if os.path.exists(self.state_path):
            with open(self.state_path, "r") as f:
                return json.load(f)
        return {"last_sync_ts": 0}

    def _save_state(self, state: Dict[str, Any]):
        with open(self.state_path, "w") as f:
            json.dump(state, f)

    @abstractmethod
    def stream_items(self, since_ts: float) -> Iterable[Dict[str, Any]]:
        """Yield dicts with keys: id, title, path, mime, text, modified_ts, permissions(optional)"""

    def chunk(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        if not text: return []
        chunks, i, n = [], 0, len(text)
        while i < n:
            chunks.append(text[i:i+chunk_size])
            i += max(1, chunk_size - overlap)
        return chunks

def load_embedder() -> SentenceTransformer:
    model = os.getenv("EMBED_MODEL", "/workspace/models/bge-base-en-v1.5")
    device = os.getenv("EMBED_DEVICE", "cpu")
    return SentenceTransformer(model, device=device)

def text_hash(s: str) -> str:
    import hashlib
    return hashlib.sha1(s.encode("utf-8")).hexdigest()
