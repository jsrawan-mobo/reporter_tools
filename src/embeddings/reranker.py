"""Rerank search results with a small cross-encoder (default: ms-marco-MiniLM-L-12, ~0.12 GB, runs locally).

Search (embeddings) finds candidates in about a second; the reranker then reads the question and each
candidate together and scores how well that candidate answers it. Tested against hand-picked answers it
found more of them than embedding order alone (see src/scripts/llm_compare.py), in a few seconds for 50.

    from reranker import Reranker, rerank
    rr = Reranker()                                    # model from [search] reranker in config.toml
    rows = rerank(rr, "What is your hope for the future?", rows, text=lambda r: r["text"], top=50)

It only scores relevance: it doesn't judge emotion or clarity, trim clips, or order a video.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).parent))
import config as C  # noqa: E402


class Reranker:
    """A cross-encoder: one relevance score per (question, candidate), higher = more relevant."""

    def __init__(self, model: Optional[str] = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = model or C.RERANKER
        self.name = f"reranker:{self.model.split('/')[-1]}"
        # same permanent cache as the search model (fastembed's default is a temp folder macOS can clear)
        cache = os.environ.get("FASTEMBED_CACHE") or str(C.MODEL_CACHE)
        self.encoder = TextCrossEncoder(model_name=self.model, cache_dir=cache)
        self.seconds = 0.0

    def score(self, query: str, documents: list[str]) -> list[float]:
        started = time.time()
        scores = [float(s) for s in self.encoder.rerank(query, documents)] if documents else []
        self.seconds += time.time() - started
        return scores


def rerank(reranker: Reranker, query: str, rows: list, text: Callable = lambda r: r["text"],
           top: int = C.RERANK_TOP) -> tuple[list, list[Optional[float]]]:
    """The first `top` rows reordered by reranker score, then the rest in their original order.

    Returns (rows, scores): scores line up with the returned rows (None for rows that weren't reranked).
    """
    head, tail = rows[:top], rows[top:]
    scores = reranker.score(query, [text(r) or "" for r in head])
    order = sorted(range(len(head)), key=lambda i: -scores[i])
    return [head[i] for i in order] + tail, [scores[i] for i in order] + [None] * len(tail)
