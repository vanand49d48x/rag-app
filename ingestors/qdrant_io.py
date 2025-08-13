import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

# Load env vars
load_dotenv("/workspace/app/rag-app/.env")

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION = os.getenv("QDRANT_COLLECTION", "company_docs")

# Init Qdrant client
client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
)

def ensure_collection(vector_size: int) -> None:
    """
    Ensure Qdrant collection exists and has correct vector size + payload index for org_id.
    """
    try:
        info = client.get_collection(COLLECTION)
        existing = info.vectors
        existing_size = None

        if isinstance(existing, qmodels.VectorParams):
            existing_size = existing.size
        elif hasattr(existing, "get"):
            existing_size = existing.get("size")

        if existing_size and existing_size != vector_size:
            raise RuntimeError(
                f"Collection '{COLLECTION}' size={existing_size} != embed size={vector_size}"
            )

    except Exception:
        # Create collection if it doesn't exist
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=qmodels.VectorParams(
                size=vector_size,
                distance=qmodels.Distance.COSINE
            ),
        )

    # Ensure payload index for org_id
    try:
        client.create_payload_index(
            collection_name=COLLECTION,
            field_name="org_id",
            field_schema=qmodels.PayloadSchemaType.KEYWORD,
        )
    except Exception as e:
        # Ignore if already exists
        if "already exists" not in str(e):
            raise

def upsert_points(points):
    """
    Upsert points into Qdrant.
    points: list of qmodels.PointStruct
    """
    return client.upsert(
        collection_name=COLLECTION,
        wait=True,
        points=points
    )

def scroll_points(limit=10, org_id=None):
    """
    Scroll through points with optional org_id filter.
    """
    query_filter = None
    if org_id:
        query_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="org_id",
                    match=qmodels.MatchValue(value=org_id)
                )
            ]
        )

    return client.scroll(
        collection_name=COLLECTION,
        limit=limit,
        with_payload=True,
        with_vectors=False,
        scroll_filter=query_filter
    )


