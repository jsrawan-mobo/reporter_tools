"""Open Qdrant (local folder or server) and set up the collection."""
from __future__ import annotations

import uuid

from qdrant_client import QdrantClient, models

import config as C


def get_client(url: str | None = None, path=None) -> QdrantClient:
    """A Qdrant server if a URL is given (or QDRANT_URL is set), else local on-disk Qdrant."""
    url = url or C.QDRANT_URL
    if url:
        return QdrantClient(url=url, api_key=C.QDRANT_API_KEY)
    path = path or C.QDRANT_PATH
    return QdrantClient(path=str(path))


def point_id(chunk_id: str) -> str:
    """Stable Qdrant id for a chunk, so re-runs update points instead of duplicating them."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"chunk:{chunk_id}"))


def ensure_collection(client: QdrantClient, name: str, dim: int, recreate: bool = False) -> None:
    exists = client.collection_exists(name)
    if exists and recreate:
        client.delete_collection(name)
        exists = False
    if exists:
        size = client.get_collection(name).config.params.vectors.size
        if size != dim:
            raise SystemExit(
                f"Collection '{name}' has {size}-dim vectors but config.DIM = {dim}. "
                "Run again with --recreate to rebuild it."
            )
        return
    client.create_collection(name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
    if C.QDRANT_URL:  # payload indexes only help a Qdrant server (the local folder ignores them, with a warning)
        for field in C.KEYWORD_INDEXES:
            client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
