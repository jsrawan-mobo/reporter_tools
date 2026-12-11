"""nomic-embed-text-v1.5 run locally with fastembed (ONNX: no torch, no API key).

The model (~550 MB) downloads once into config.MODEL_CACHE.
Vectors match sentence-transformers' nomic v1.5 output when the same prefix is used.
"""
from __future__ import annotations

import numpy as np

import config as C


def matryoshka(vectors, dim: int) -> np.ndarray:
    """Unit-length vectors; below the full size, truncated the way nomic recommends."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if dim < arr.shape[1]:
        arr = (arr - arr.mean(axis=1, keepdims=True)) / np.sqrt(arr.var(axis=1, keepdims=True) + 1e-5)
        arr = arr[:, :dim]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms == 0, 1, norms)


class Embedder:
    def __init__(self, model: str = C.MODEL, dim: int = C.DIM):
        from fastembed import TextEmbedding

        self.model_name, self.dim = model, dim
        self._model = TextEmbedding(model_name=model, cache_dir=str(C.MODEL_CACHE))

    def _embed(self, texts: list[str]) -> np.ndarray:
        return matryoshka(list(self._model.embed(texts, batch_size=C.BATCH_SIZE)), self.dim)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([C.DOC_PREFIX + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([C.QUERY_PREFIX + text])[0]

    def embed_query_batch(self, texts: list[str]) -> np.ndarray:
        """Many short texts embedded as queries, e.g. to compare questions with a question."""
        return self._embed([C.QUERY_PREFIX + t for t in texts])
