"""Settings for embedding the clean_and_chunk output into Qdrant.

Change values here, or override the ones marked (env) with environment variables.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from project_config import setting  # noqa: E402  (config.toml in the repo root, [search] section)

# --- input: output of src/clean_and_chunk/run.py -----------------------------
CHUNKS_FILE = HERE.parent / "clean_and_chunk" / "output" / "chunks.parquet"  # .jsonl also works
TEXT_FIELD = "embed_text"        # what gets embedded ([role · speaker · ...] header + cleaned text)
ID_FIELD = "chunk_id"            # unique id per chunk, e.g. "20241205_elena_mom#000"

# --- model -------------------------------------------------------------------
MODEL = setting("search", "embedding_model", "nomic-ai/nomic-embed-text-v1.5", env="EMBEDDING_MODEL")
DIM = int(setting("search", "embedding_dim", 768))  # nomic v1.5 also supports 512 / 256 / 128 / 64 (Matryoshka)
# nomic expects these task prefixes; documents and queries must use the matching pair.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
BATCH_SIZE = 32
MODEL_CACHE = Path(os.environ.get("FASTEMBED_CACHE", Path.home() / ".cache" / "fastembed"))  # (env)

# --- reranking (reranker.py) --------------------------------------------------
# A small cross-encoder rescores the top search results; tested best of the options (fast, local).
RERANKER = setting("search", "reranker", "Xenova/ms-marco-MiniLM-L-12-v2", env="RERANKER_MODEL")
RERANK_TOP = int(setting("search", "rerank_top", 50))   # how many of the top results it rescores

# --- Qdrant ------------------------------------------------------------------
# Local on-disk Qdrant: no server or Docker needed (one program at a time can open it).
QDRANT_PATH = Path(os.environ.get("QDRANT_PATH", HERE / "qdrant_data"))  # (env)
# Set to use a Qdrant server instead, e.g. http://localhost:6333  (docker run -p 6333:6333 qdrant/qdrant)
QDRANT_URL = setting("search", "qdrant_url", None, env="QDRANT_URL")  # (env / config.toml)
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY") or None  # (env only: it's a secret)
COLLECTION = setting("search", "collection", "interview_chunks", env="QDRANT_COLLECTION")  # (env / config.toml)

# Payload fields indexed for fast filtering (e.g. only role = "Mom", only one collection).
KEYWORD_INDEXES = [
    "video_id", "collection", "role", "speaker", "year_month", "content_type",
    "lang", "qa_role", "themes", "people", "places", "orgs",
]
