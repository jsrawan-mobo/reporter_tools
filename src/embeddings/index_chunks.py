"""Embed the clean_and_chunk chunks and store them in Qdrant.

    poetry run python src/embeddings/index_chunks.py                 # local Qdrant in src/embeddings/qdrant_data/
    poetry run python src/embeddings/index_chunks.py --url http://localhost:6333   # a Qdrant server
    poetry run python src/embeddings/index_chunks.py --recreate      # rebuild the collection from scratch

Re-running is cheap: only new or changed chunks are embedded, and chunks no longer in
the chunks file are removed, so the collection always matches the latest run.py output.
Every chunk field (speaker, role, start time, themes, ...) is stored as payload.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import config as C  # noqa: E402
from qdrant_client import models  # noqa: E402
from qdrant_store import ensure_collection, get_client, point_id  # noqa: E402


def load_chunks(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"Chunks file not found: {path}\nRun first:  poetry run python src/clean_and_chunk/run.py")
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_json(path, lines=True)
    for col in (C.ID_FIELD, C.TEXT_FIELD):
        if col not in df.columns:
            raise SystemExit(f"{path.name} has no '{col}' column")
    if df[C.ID_FIELD].duplicated().any():
        raise SystemExit(f"{path.name} has duplicate {C.ID_FIELD} values")
    return df.to_dict("records")


def to_payload(row: dict) -> dict:
    """Plain JSON values for Qdrant (numpy -> Python, NaN -> None)."""
    out = {}
    for key, value in row.items():
        if isinstance(value, np.ndarray):
            value = value.tolist()
        elif isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and math.isnan(value):
            value = None
        out[key] = value
    if isinstance(out.get("theme_scores"), str):
        try:
            out["theme_scores"] = json.loads(out["theme_scores"])
        except ValueError:
            pass
    return out


def text_hash(text: str) -> str:
    """Changes when the text, model, size or prefix changes -> that chunk is re-embedded."""
    return hashlib.sha1(f"{C.MODEL}|{C.DIM}|{C.DOC_PREFIX}|{text}".encode()).hexdigest()


def existing_hashes(client, collection: str) -> dict[str, str]:
    """chunk_id -> embed hash for every point already stored."""
    found, offset = {}, None
    while True:
        points, offset = client.scroll(
            collection, limit=1000, offset=offset, with_vectors=False,
            with_payload=[C.ID_FIELD, "_embed_hash"],
        )
        for p in points:
            found[p.payload.get(C.ID_FIELD)] = p.payload.get("_embed_hash")
        if offset is None:
            return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", default=str(C.CHUNKS_FILE), help="chunks.parquet or chunks.jsonl")
    ap.add_argument("--url", help="Qdrant server URL (default: local folder config.QDRANT_PATH)")
    ap.add_argument("--path", help="local Qdrant folder (default: src/embeddings/qdrant_data)")
    ap.add_argument("--qdrant-collection", dest="collection", default=C.COLLECTION, help="Qdrant collection name")
    ap.add_argument("--recreate", action="store_true", help="delete and rebuild the collection")
    ap.add_argument("--keep-stale", action="store_true", help="don't remove chunks that are no longer in the file")
    a = ap.parse_args()

    started = time.time()
    rows = load_chunks(Path(a.chunks).expanduser())
    print(f"{len(rows)} chunks from {a.chunks}")

    client = get_client(a.url, a.path)
    print(f"Qdrant: {a.url or C.QDRANT_URL or (a.path or C.QDRANT_PATH)}  collection '{a.collection}'")
    ensure_collection(client, a.collection, C.DIM, recreate=a.recreate)

    stored = existing_hashes(client, a.collection)
    todo = [r for r in rows if stored.get(r[C.ID_FIELD]) != text_hash(r[C.TEXT_FIELD])]
    print(f"{len(rows) - len(todo)} unchanged, {len(todo)} to embed")

    if todo:
        from embedder import Embedder

        print(f"Loading {C.MODEL} ({C.DIM} dims) ...")
        embedder = Embedder()
        for start in range(0, len(todo), C.BATCH_SIZE * 4):
            batch = todo[start : start + C.BATCH_SIZE * 4]
            vectors = embedder.embed_documents([r[C.TEXT_FIELD] for r in batch])
            client.upsert(a.collection, points=[
                models.PointStruct(
                    id=point_id(r[C.ID_FIELD]),
                    vector=vec.tolist(),
                    payload={**to_payload(r), "_embed_hash": text_hash(r[C.TEXT_FIELD]), "_model": C.MODEL},
                )
                for r, vec in zip(batch, vectors)
            ])
            print(f"  {min(start + len(batch), len(todo))}/{len(todo)} embedded")

    current = {r[C.ID_FIELD] for r in rows}
    stale = [cid for cid in stored if cid not in current]
    if stale and not a.keep_stale:
        client.delete(a.collection, points_selector=models.PointIdsList(points=[point_id(c) for c in stale]))
        print(f"Removed {len(stale)} chunk(s) no longer in the chunks file")

    total = client.count(a.collection, exact=True).count
    print(f"Done in {time.time() - started:.0f}s: {total} chunks in '{a.collection}'")
    print('Try:  poetry run python src/embeddings/search.py "what was the hardest part?"')
    client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
