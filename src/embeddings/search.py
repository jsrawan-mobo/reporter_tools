"""Search the embedded chunks: a quick check that the index works.

    poetry run python src/embeddings/search.py "what was the hardest part?"
    poetry run python src/embeddings/search.py "nights in the shelter" -k 10 --role Mom
    poetry run python src/embeddings/search.py "school" --collection <collection> --speaker <name>
    poetry run python src/embeddings/search.py "hope for the future" -k 20 --csv hope.csv   # save the results

A saved CSV (same columns as the dashboard's Search download) can be cut into clips:
    poetry run python src/scripts/cut_search.py --csv hope.csv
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

CSV_COLUMNS = ["Rank", "Rerank", "Score", "Video", "Speaker", "Role", "Collection", "Start", "End", "Text", "Date",
               "Source", "Start (s)", "End (s)", "Chunk"]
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


def hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def result_rows(hits, scores=None) -> list[dict]:
    """Search hits as rows with times in the source video (the dashboard's Search CSV columns)."""
    rows = []
    for rank, (h, rr) in enumerate(zip(hits, scores or [None] * len(hits)), 1):
        p = h.payload
        # source_start: where the chunk begins in the video (start/end are on the cleaned transcript's timeline)
        start = float(p.get("source_start") if p.get("source_start") is not None else p.get("start") or 0)
        end = start + float(p.get("end") or 0) - float(p.get("start") or 0)
        rows.append({
            "Rank": rank, "Rerank": round(rr, 2) if rr is not None else None, "Score": round(h.score, 3),
            "Video": p.get("title"), "Speaker": p.get("speaker"), "Role": p.get("role"),
            "Collection": p.get("collection"), "Start": hms(start), "End": hms(end), "Text": p.get("text"),
            "Date": p.get("date"), "Source": p.get("source_file"), "Start (s)": round(start, 2),
            "End (s)": round(end, 2), "Chunk": p.get("chunk_id"),
        })
    return rows


def run_search(query: str, k: int = 5, rerank_on: bool = True, url=None, path=None,
               qdrant_collection: str = C.COLLECTION, **filters) -> list[dict]:
    """Search (+ rerank) and return the top k as rows (see result_rows)."""
    client = get_client(url, path)
    try:
        if not client.collection_exists(qdrant_collection):
            raise SystemExit(f"No collection '{qdrant_collection}'. Build the index first: ./build-search-index.sh")
        hits = search(client, Embedder(), query, max(k, C.RERANK_TOP) if rerank_on else k, qdrant_collection,
                      **filters)
        scores = None
        if rerank_on and hits:
            from reranker import Reranker, rerank

            hits, scores = rerank(Reranker(), query, hits, text=lambda h: h.payload.get("text", ""))
        return result_rows(hits[:k], (scores or [None] * len(hits))[:k])
    finally:
        client.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5, help="number of results")
    ap.add_argument("--url", help="Qdrant server URL (default: local folder)")
    ap.add_argument("--path", help="local Qdrant folder")
    ap.add_argument("--qdrant-collection", default=C.COLLECTION, help="Qdrant collection name")
    ap.add_argument("--no-rerank", dest="rerank", action="store_false",
                    help=f"embedding order only (default: rerank the top {C.RERANK_TOP} with {C.RERANKER.split('/')[-1]})")
    ap.add_argument("--csv", help="also save the results to this CSV (input for src/scripts/cut_search.py)")
    for field in FILTERS:
        ap.add_argument(f"--{field.replace('_', '-')}", dest=field, help=f"only chunks with this {field}")
    a = ap.parse_args()

    client = get_client(a.url, a.path)
    if not client.collection_exists(a.qdrant_collection):
        print(f"No collection '{a.qdrant_collection}'. Run first:  poetry run python src/embeddings/index_chunks.py")
        return 1
    filters = {f: getattr(a, f) for f in FILTERS}
    hits = search(client, Embedder(), a.query, max(a.k, C.RERANK_TOP) if a.rerank else a.k, a.qdrant_collection,
                  **filters)
    scores = [None] * len(hits)
    if a.rerank and hits:
        from reranker import Reranker, rerank

        hits, scores = rerank(Reranker(), a.query, hits, text=lambda h: h.payload.get("text", ""))
    if not hits:
        print("No results.")
    for hit, rr in list(zip(hits, scores))[:a.k]:
        p = hit.payload
        rr_txt = f"rerank {rr:6.2f}  " if rr is not None else ""
        print(f"{rr_txt}{hit.score:.3f}  {p.get('title')}  ({p.get('role')}, {p.get('collection')})  at {p.get('start_hms')}")
        print(textwrap.indent(textwrap.fill(p.get("text", ""), 100, max_lines=4, placeholder=" ..."), "       "))
        print()
    client.close()
    if a.csv:
        import csv

        out = Path(a.csv).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, CSV_COLUMNS)
            w.writeheader()
            w.writerows(result_rows(hits[:a.k], scores[:a.k]))
        print(f"Saved {min(len(hits), a.k)} results to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
