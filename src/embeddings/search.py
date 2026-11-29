"""Search the embedded chunks: a quick check that the index works.

    poetry run python src/embeddings/search.py "what was the hardest part?"
    poetry run python src/embeddings/search.py "nights in the shelter" -k 10 --role Mom
    poetry run python src/embeddings/search.py "school" --collection HearOurStories --speaker Olga
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import config as C  # noqa: E402
from embedder import Embedder  # noqa: E402
from qdrant_client import models  # noqa: E402
from qdrant_store import get_client  # noqa: E402

FILTERS = ("collection", "role", "speaker", "video_id", "year_month", "content_type", "themes", "places")


def search(client, embedder: Embedder, query: str, k: int = 5, qdrant_collection: str = C.COLLECTION, **filters):
    """Top-k chunks for a question. filters: field=value (e.g. role="Mom") on payload fields."""
    conditions = [
        models.FieldCondition(key=key, match=models.MatchValue(value=value))
        for key, value in filters.items() if value
    ]
    return client.query_points(
        qdrant_collection,
        query=embedder.embed_query(query).tolist(),
        limit=k,
        with_payload=True,
        query_filter=models.Filter(must=conditions) if conditions else None,
    ).points


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5, help="number of results")
    ap.add_argument("--url", help="Qdrant server URL (default: local folder)")
    ap.add_argument("--path", help="local Qdrant folder")
    ap.add_argument("--qdrant-collection", default=C.COLLECTION, help="Qdrant collection name")
    for field in FILTERS:
        ap.add_argument(f"--{field.replace('_', '-')}", dest=field, help=f"only chunks with this {field}")
    a = ap.parse_args()

    client = get_client(a.url, a.path)
    if not client.collection_exists(a.qdrant_collection):
        print(f"No collection '{a.qdrant_collection}'. Run first:  poetry run python src/embeddings/index_chunks.py")
        return 1
    hits = search(client, Embedder(), a.query, a.k, a.qdrant_collection, **{f: getattr(a, f) for f in FILTERS})
    if not hits:
        print("No results.")
    for hit in hits:
        p = hit.payload
        print(f"{hit.score:.3f}  {p.get('title')}  ({p.get('role')}, {p.get('collection')})  at {p.get('start_hms')}")
        print(textwrap.indent(textwrap.fill(p.get("text", ""), 100, max_lines=4, placeholder=" ..."), "       "))
        print()
    client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
