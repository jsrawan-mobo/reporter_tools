# Reporter Tools

Reporter Tools turns interview videos into searchable transcripts and short edited videos, on your own computer.
Videos are transcribed and translated with Whisper, the transcripts are cleaned, cut into chunks and embedded, and
a dashboard in your browser lets you search them by meaning, find everyone's answer to a question, and cut the
best moments into one video with subtitles.

**To install it, and for every file and how to test each script, see [SCRIPTS.md](SCRIPTS.md).**

---

## What you can do (the dashboard)

Open http://localhost:8501 after setup. The sidebar shows your **input** folder (where the videos are, read-only)
and your **output** folder (where everything new is saved).

| Tab | What it does |
|---|---|
| 🎙️ **Transcribe & translate** | Give the path of a video → **Check** (does it exist, how long is it, is it already transcribed) → transcribe in its own language and translate to English. Save the subtitles to a folder you choose, or just download them. **🧠 Convert to embeddings** then cleans, chunks and embeds the new transcript so it shows up in search. |
| 🔎 **Search interviews** | Ask in plain English (*"what was the hardest part of leaving home?"*) → every matching moment with its video and timestamp. The top 50 are reranked by default for better order; tick *Interviews only* to hide other content. Send rows to the Video builder or download a CSV. |
| 💬 **Questions & answers** | A question → everyone who was asked it, with their answer, and every place the question was asked. |
| 🎬 **Video builder** | Clips from the other tabs → reorder, trim, remove → **Generate video** (one file, captions drawn on) → download. |

---

## How it works

```
 Input folder (Google Drive or local, read-only)
   videos ──► Whisper (whisper.cpp, local) ──► .srt subtitles: original language + English
                                                    │
   all *_optimized.srt ──► zip ──► clean & chunk ───┘
                                     • drop duplicates and filler, fix punctuation
                                     • ~120-word chunks that end on a full sentence
                                     • each chunk keeps its video, speaker, start/end time
                                          │
                                          ▼
                    nomic-embed-text-v1.5 (local) ──► Qdrant index (a local folder)
                                          │
   question ──► embed ──► top matches ──► MiniLM reranker ──► results ──► ffmpeg cuts + joins ──► video
                                                                                                    │
                                                              Output folder (videos, CSVs, .srt) ◄──┘
```

- **Transcription:** `whisper.cpp` with the `large-v3` model, on your GPU if you have one (Macs automatically).
  Two passes: the original language, then English (skipped if the speech is already English).
- **Clean and chunk** (`src/clean_and_chunk/`): removes duplicate transcripts and repeated lines, adds punctuation,
  and splits each transcript into chunks of about 120 words that start and end on sentence boundaries.
- **Embeddings** (`src/embeddings/`): `nomic-embed-text-v1.5` through fastembed (ONNX, CPU, no API key), stored in a
  local Qdrant folder. Re-running only embeds new or changed chunks.
- **Reranking:** the embedding search finds what is *on topic*; a small cross-encoder (`ms-marco-MiniLM-L-12-v2`,
  ~120 MB, ~1–2 s for 50 results) then reads each question–answer pair together and reorders the top 50.
- **Videos** (`src/scripts/montage.py`): ffmpeg cuts each clip from the source video, joins them and draws the
  subtitles on.

### Design choices

1. **Local AI, consumer hardware.** Whisper, the embedding model and the reranker all run on a laptop.
2. **Drive-backed, read-only input.** Videos stay where they are (Google Drive for Desktop or any folder). The app
   only reads them; output folders inside the input folder are refused.
3. **Open-source models.** No paid API is needed for anything in the dashboard.
4. **Private by design.** Interview content, transcripts, the search index and your settings never go into git or
   the Docker image.
5. **Offline after setup.** Once the models are downloaded, nothing needs the internet (except Drive syncing).
6. **Batch first, quick re-index.** Build the index once; adding a video only embeds its new chunks.

---

## Command-line tools

The dashboard covers daily use. These are for batch work (inputs, outputs and how to test each: [SCRIPTS.md](SCRIPTS.md)):

| Command | What it does |
|---|---|
| `./docker-up.sh` | Build and start the dashboard in Docker (`--stop`, `--logs`) |
| `./build-search-index.sh` | Transcripts → chunks → embeddings (`--local`, `--skip-zip`, `--recreate`) |
| `src/embeddings/search.py "<question>"` | Search from the terminal (reranked; `--no-rerank` to turn it off) |
| `src/scripts/cut_search.py "<question>"` | Search → copy the source videos locally → cut every result into a clip (`--join` for one video, `--csv` to cut a saved search) |
| `notebooks/video_archive.ipynb` | "What's in our video archive": the archive's numbers, most-asked questions, their order and a topic map, recomputed from the data (clear outputs before committing) |
| `src/embeddings/visualize.py` | Map of the index: every chunk as a dot, coloured by type/speaker/theme; `--query` places questions on it |
| `./generate-all.sh` | One video + CSV per central point, in the background |
| `src/scripts/rerank_points.py` | Build a reviewed ("reranked") version of a point's video from a `rerank.json` |
| `./qa-all.sh`, `src/scripts/qa_longform.py` | Long-form Q&A video per interview (for YouTube), with chapters |
| `src/clean_and_chunk/restructure_zip.py` | Give a flat zip of transcripts its folder structure back |
| `src/scripts/llm_compare.py` | Compare LLMs and rerankers as the "editor" that picks and trims clips |
| `./drive-make-local.sh` | Download online-only Drive videos ahead of time |

Run Python scripts with `poetry run python <script>`.

### Comparing LLMs (optional)

`llm_compare.py` gives each contestant the same job: take the top 50 search results for a question, judge them,
trim them and pick one answer per person. Contestants: `none` (similarity order), `reranker:<model>`,
`ollama:<model>` (local, e.g. `llama3.1:8b`, `qwen2.5:7b`), and `gemini:<model>` / `openai:<model>`. It scores them
against hand-made videos and hand-reviewed rankings. The cloud models send transcripts to Google or OpenAI, so
only use them on interview data with approval. Keys go in `.env`.

---

## Repo map

```
config.example.toml        settings template → copy to config.toml (the only file you edit)
docker-up.sh               start the dashboard in Docker
build-search-index.sh      build or update the search index
generate-all.sh, qa-all.sh background batch jobs
drive-make-local.sh        download Drive videos ahead of time
setup.sh, setup_gpu.sh     install without Docker / GPU Whisper
Dockerfile, docker-compose.yml, docker/   the Docker image and its helpers
ui/app.py                  the dashboard
src/project_config.py      reads config.toml (input folder, output folder, settings)
src/clean_and_chunk/       transcripts → cleaned sentences → chunks
src/embeddings/            chunks → embeddings → Qdrant; search; reranker
src/scripts/               transcribe, add videos to search, cut/join (montage), Q&A, central points,
                           rerank_points, qa_longform, llm_compare, Drive helpers
src/llm/                   one interface for Ollama / Gemini / OpenAI models
scratch/                   code kept aside, not used by the app
```

## What stays private

These are git-ignored and never committed: `config.toml`, `.env`, Drive sign-in files (`credentials.json`,
`token.json`), transcripts zips (`src/clean_and_chunk/data/`), chunks (`src/clean_and_chunk/output/`), the search
index (`src/embeddings/qdrant_data/`), Whisper models, and everything in `outputs/`. All of it can be rebuilt.

## License

See [LICENSE](LICENSE).
