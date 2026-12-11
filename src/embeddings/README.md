# embeddings

Embeds the chunks made by `src/clean_and_chunk` with **nomic-embed-text-v1.5** and stores them in **Qdrant**.

```sh
# from the repo root
poetry run python src/clean_and_chunk/run.py          # 1. make chunks (if not done yet)
poetry run python src/embeddings/index_chunks.py      # 2. embed + store in Qdrant
poetry run python src/embeddings/search.py "what was the hardest part?"   # 3. try it
```

- **Qdrant runs locally with no server**: data is saved in `src/embeddings/qdrant_data/` (git-ignored,
  it contains interview text). Only one program can open that folder at a time.
  To use a Qdrant server instead: `docker run -p 6333:6333 qdrant/qdrant`, then add `--url http://localhost:6333`
  (or set `QDRANT_URL`).
- **The model runs on your machine** (fastembed / ONNX, no API key). It downloads once (~550 MB) to `~/.cache/fastembed`.
- **Re-running is cheap**: only new or changed chunks are embedded; chunks no longer in `chunks.parquet` are removed.
  `--recreate` rebuilds everything.

## What is stored

One Qdrant point per chunk:
- **vector**: embedding of `"search_document: " + embed_text`
  (`embed_text` = `[role · speaker · collection · type · month]` header + cleaned text)
- **payload**: every chunk field (`text`, `title`, `speaker`, `role`, `collection`, `start`, `start_hms`,
  `themes`, `people`, `places`, `questions`, ...). Filter fields are indexed (see `config.KEYWORD_INDEXES`).

Queries must be embedded with `"search_query: "` and the same model and size; `embedder.Embedder.embed_query` does that.

## Files

| file | what |
|---|---|
| `config.py` | model, vector size, prefixes, Qdrant location, collection name |
| `embedder.py` | nomic model via fastembed |
| `qdrant_store.py` | open Qdrant, create the collection and payload indexes |
| `index_chunks.py` | chunks → embeddings → Qdrant |
| `search.py` | search from the command line; `search()` for use in code (e.g. Streamlit) |
