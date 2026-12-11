# Reporter Tools: setup, every file, and how to test each script

What the tool does and how it works: [README.md](README.md).

1. [Setup](#1-setup) (once)
2. [Every file in the repo](#2-every-file-in-the-repo), one line each
3. [How to test each script](#3-how-to-test-each-script): command, input, output, what to check
4. [Run any script in IPython](#4-run-any-script-in-ipython) and load its functions and data
5. [What's saved where](#5-whats-saved-where), [Windows](#6-windows), [Troubleshooting](#7-troubleshooting)

All Python commands run from the repo root with `poetry run python …`.

---

## 1. Setup

### Step 1: get the code

```bash
git clone https://github.com/jsrawan-mobo/reporter_tools.git
cd reporter_tools
git checkout feature/poc-reporter-tools     # until it is merged into main
```

### Step 2: set your input and output folders (`config.toml`)

```bash
cp config.example.toml config.toml        # Windows: copy config.example.toml config.toml
```

Set these under `[google_drive]`, with **single quotes** around paths:

| Setting | What to put | Required? |
|---|---|---|
| `content_dir` | **Input:** the folder with the videos.<br>Mac (Drive): `'~/Library/CloudStorage/GoogleDrive-<you>/Shared drives/<drive>/content'`<br>Windows (Drive): `'G:\Shared drives\<drive>\content'`<br>Local: any folder | **yes** |
| `output_dir` | **Output:** where new transcripts, videos and CSVs go. Empty = `./outputs`. Must not be inside the input folder. | no |

The input folder is only ever read. Everything else in the file has working defaults.
Check it with `poetry run python src/project_config.py`. `config.toml` is git-ignored.

**Finding a Drive folder's path on a Mac:** in Finder, right-click the folder, hold **Option**, choose
**Copy "…" as Pathname**.

### Step 3: install and start the dashboard

**Option A, Docker (recommended).** With Docker Desktop running:
```bash
./docker-up.sh            # first run ~5 min + Whisper models (~3 GB); prints http://localhost:8501
./docker-up.sh --stop     # stop;  --logs to follow the logs;  PORT=8502 ./docker-up.sh for another port
```
Run `./docker-up.sh` again after changing `config.toml` or pulling new code.

**Option B, no Docker (Mac / Ubuntu).**
```bash
./setup.sh                              # once: ffmpeg, Python 3.12, Poetry, whisper.cpp + models (~3 GB)
poetry install                          # Python packages (+ IPython, Jupyter for development)
poetry run streamlit run ui/app.py      # → http://localhost:8501
```
NVIDIA GPU for transcription: `./setup_gpu.sh` (Macs use the GPU automatically).

The command-line scripts in section 3 need Option B's `poetry install` (Python packages only is enough for most;
`./setup.sh` is only needed for transcription).

### Step 4: build the search index

```bash
./build-search-index.sh            # with Docker
./build-search-index.sh --local    # without Docker
```
Collects every `*_optimized.srt` from the input folder into a zip, cleans and chunks them, and embeds the chunks
into `src/embeddings/qdrant_data/`. First run 5–10 min; later runs only embed new or changed chunks.
`--skip-zip` reuses the last zip; `--recreate` rebuilds the index from scratch.

---

## 2. Every file in the repo

### Top level

| File | What it is |
|---|---|
| `README.md` | What the tool does, how it works, design choices |
| `SCRIPTS.md` | This file: setup, every file, how to test each script |
| `config.example.toml` | Settings template; copy to `config.toml` (git-ignored) and edit |
| `pyproject.toml`, `poetry.lock` | Python dependencies (dev group: IPython, Jupyter kernel, matplotlib, nbconvert) |
| `setup.sh` | Install everything without Docker: ffmpeg, Python, Poetry, whisper.cpp and its models |
| `setup_gpu.sh` | Build whisper.cpp for your GPU (CUDA / Vulkan); `--check` only reports |
| `Dockerfile` | The dashboard's image (Python packages, ffmpeg, whisper.cpp; no interview data) |
| `docker-compose.yml` | Runs the image: input folder mounted read-only, output folder writable |
| `docker-up.sh` | Build and start the dashboard in Docker, wait until it's up (`--stop`, `--logs`) |
| `build-search-index.sh` | Transcripts → zip → clean and chunk → embeddings, in one command |
| `generate-all.sh` | Run `generate_all_points.py` in the background, keeping the Mac awake (`--status`, `--log`, `--stop`) |
| `qa-all.sh` | Run `qa_longform.py build --all` in the background (`--status`, `--log`, `--stop`) |
| `drive-make-local.sh` | Download online-only Google Drive videos to this computer ahead of time |
| `rclone-content-all.sh` | Copy the whole Drive content folder locally with rclone (read-only scope). **Not in use; don't run it** |
| `LICENSE` | License |

### `docker/`

| File | What it is |
|---|---|
| `config-env.sh` | Reads `config.toml` for the Docker scripts (input/output folders) |
| `download_models.py` | Downloads the Whisper and VAD models into the container on first start |
| `drive-helper.sh` | Runs on your computer; downloads online-only Drive videos when the dashboard in Docker asks |

### `ui/`

| File | What it is |
|---|---|
| `app.py` | The Streamlit dashboard: Transcribe & translate, Search, Questions & answers, Video builder |

### `src/`

| File | What it is |
|---|---|
| `project_config.py` | Reads `config.toml`: `content_dir()`, `output_dir()`, `setting()`; run it to check your setup |
| `llm/__init__.py` | One interface (`get_llm("ollama:…")`) to ask Ollama, Gemini or OpenAI for JSON |

### `src/clean_and_chunk/`: transcripts → sentences → chunks

| File | What it is |
|---|---|
| `README.md` | Details of the cleaning and chunking pipeline |
| `make_srt_zip.py` | **Script.** Collect every `*_optimized.srt` in the input folder into `data/optimized_srts_<date>.zip` |
| `restructure_zip.py` | **Script.** Give a flat zip of transcripts its folder structure back |
| `run.py` | **Script.** Clean, punctuate and chunk the newest zip → `output/` |
| `config.py` | Every setting and word list the pipeline uses |
| `srt_io.py` | Find the zip, read transcripts, parse SRT into cues |
| `metadata.py` | Collection, date, role, speaker and content type from folder/file names |
| `manifest_overrides.csv` | Hand corrections to that metadata |
| `dedupe.py` | Find exact and near-duplicate transcripts |
| `clean_text.py` | Cue cleaning: timing, Whisper loops, set-up chatter, language flags |
| `punctuate.py` | Cues → punctuated, timed sentences (rules, Ollama or a punctuation model) |
| `chunking.py` | Sentences → ~120-word chunks ending on sentence boundaries |
| `enrich.py` | Chunk metadata: questions, themes, quality, the text to embed |

### `src/embeddings/`: chunks → search index → search

| File | What it is |
|---|---|
| `README.md` | Details of the embeddings and search |
| `index_chunks.py` | **Script.** Embed `chunks.parquet` into the Qdrant index (only new/changed chunks) |
| `search.py` | **Script.** Search from the terminal (reranked); `--csv` saves the results |
| `visualize.py` | **Script.** HTML map of the index: every chunk a dot, similar chunks close together |
| `config.py` | Embedding model, Qdrant folder, collection name |
| `embedder.py` | nomic-embed-text-v1.5 via fastembed (local, no API key) |
| `qdrant_store.py` | Open the local Qdrant folder (or a server) and set up the collection |
| `reranker.py` | MiniLM cross-encoder that reorders the top 50 results |

### `src/scripts/`: transcription, Q&A, videos

| File | What it is |
|---|---|
| `transcribe_video.py` | **Script.** One video → `.srt` and `_optimized.srt` with whisper.cpp (optionally translated) |
| `add_videos.py` | Check, transcribe, save and add a video to search (used by the Transcribe tab) |
| `qa_pairs.py` | **Script.** Every interviewer question paired with the answer that follows; search them |
| `cut_search.py` | **Script.** Search results (or a saved CSV) → copy source videos locally → one clip per result |
| `central_points.py` | **Script.** Match every answer to a central point → the "master CSV" |
| `generate_all_points.py` | **Script.** A CSV and a video for every central point (resumable) |
| `point_video.py` | Build one central point's video, clips, `.srt`, highlights and `.mp3` |
| `rerank_points.py` | **Script.** Build a reviewed version of a point's video from a `rerank.json` |
| `qa_longform.py` | **Script.** One long Q&A video per interview, with pauses cut and YouTube chapters |
| `llm_compare.py` | **Script.** Compare LLMs and rerankers at picking and trimming answers, against hand-made videos |
| `montage.py` | Cut clips with ffmpeg, draw captions, snap cuts to pauses, join into one video |
| `drive_local.py` | Make an online-only Drive file local before reading it, with progress |
| `google_drive.py` | **Script.** Read single files from Drive through the Drive API (`ls`, `cat`, `get`) |
| `whisper_output_splitter.py` | **Script.** The original batch transcription pipeline (project CSV → audio → SRT) |
| `gemini_transcriber.py` | Gemini transcription backend for `whisper_output_splitter.py` (sends audio to Google) |

### Other

| File | What it is |
|---|---|
| `notebooks/video_archive.ipynb` | "What's in our video archive": numbers, most-asked questions, topic map, recomputed from the data |
| `scratch/` | Code kept aside, not used by the app |

---

## 3. How to test each script

Test in this order: each step's output is the next step's input. Commands that only read are marked **safe**.
None of them write to the input folder.

**Quick check of everything (≈10 min, after setup step 4):**
```bash
poetry run python src/project_config.py
poetry run python src/embeddings/search.py "hope for the future" -k 3
poetry run python src/scripts/qa_pairs.py "What is your hope for the future?" -k 3
poetry run python src/scripts/cut_search.py "hope for the future" -k 2 --dry-run
poetry run python src/embeddings/visualize.py --no-open
```

> The search index can only be opened by one program at a time. If a script says *"already accessed by another
> instance of Qdrant client"*, stop the dashboard (or the other script) first. `visualize.py` reads a copy, so it
> always works.

### Setup and data

#### `project_config.py` (safe)
```bash
poetry run python src/project_config.py
```
- **Input:** `config.toml`.
- **Output:** printed: the settings file, `content_dir` and `output_dir`.
- **Check:** both lines end in `OK` (if not, it lists the Drive content folders it can find).

#### `make_srt_zip.py`
```bash
poetry run python src/clean_and_chunk/make_srt_zip.py --dry-run    # safe: list only
poetry run python src/clean_and_chunk/make_srt_zip.py
```
- **Input:** every `*_optimized.srt` under `content_dir` (or `--src <folder>`).
- **Output:** `src/clean_and_chunk/data/optimized_srts_<date-time>.zip`.
- **Check:** the printed file count; `unzip -l <zip> | head` shows `<collection>/<folder>/<name>_optimized.srt`.

#### `restructure_zip.py` (only for a flat zip, e.g. a Drive download)
```bash
poetry run python src/clean_and_chunk/restructure_zip.py src/clean_and_chunk/data/originals/<flat>.zip
```
- **Input:** a zip with every `.srt` in one folder; reads file *names* in `content_dir` to place them.
- **Output:** `src/clean_and_chunk/data/<flat>_structured.zip` and a `.csv` next to it (where each file went).
- **Check:** the CSV: few rows should be under `Unsorted`.

#### `run.py` (clean and chunk)
```bash
poetry run python src/clean_and_chunk/run.py
```
- **Input:** the newest zip in `src/clean_and_chunk/data/` (or `--zip <file>`).
- **Output:** `src/clean_and_chunk/output/`: `files.csv` (one row per transcript and what happened to it:
  kept, duplicate, excluded…), `documents.csv`, `sentences.parquet` (timed sentences), `chunks.parquet`.
- **Check:** the summary at the end (files kept, chunks); open `files.csv` and look at the `status` column.

#### `index_chunks.py` (embed)
```bash
poetry run python src/embeddings/index_chunks.py
```
- **Input:** `src/clean_and_chunk/output/chunks.parquet`.
- **Output:** the Qdrant index in `src/embeddings/qdrant_data/`. `--recreate` rebuilds it.
- **Check:** ends with `Done in …s: <N> chunks in 'interview_chunks'`; running it again embeds 0 new chunks.

#### `build-search-index.sh`
```bash
./build-search-index.sh --local      # or without --local for Docker
```
- **Input / output:** the three steps above in one go (`make_srt_zip` → `run` → `index_chunks`).

### Search and exploring

#### `search.py` (safe)
```bash
poetry run python src/embeddings/search.py "what was the hardest part of leaving home?" -k 5
poetry run python src/embeddings/search.py "hope for the future" -k 20 --role Mom --csv outputs/hope.csv
```
- **Input:** a question; optional filters `--collection`, `--role`, `--speaker`, `--content-type`; `--no-rerank`.
- **Output:** printed results (score, speaker, video, time, text); with `--csv`, the same columns as the
  dashboard's Search download.
- **Check:** results are on topic; the same question in the dashboard gives the same top results.

#### `visualize.py` (safe)
```bash
poetry run python src/embeddings/visualize.py --query "hope for the future" --query "leaving home"
```
- **Input:** a copy of the search index; optional `--query` (repeatable), `--interviews-only`, `--method pca`.
- **Output:** one HTML file, `outputs/embedding-map/<date-time>.html`, opened in the browser.
- **Check:** dots grouped by colour (content type); each query shows as a star with its top 50 ringed.

#### `qa_pairs.py` (safe)
```bash
poetry run python src/scripts/qa_pairs.py --list                                   # every question found
poetry run python src/scripts/qa_pairs.py "What is your hope for the future?" -k 5
```
- **Input:** `sentences.parquet` and `chunks.parquet`.
- **Output:** printed: each matching question with speaker, video, time and the start of the answer.
- **Check:** `--list` ends with `<N> questions in <M> videos`.

#### `notebooks/video_archive.ipynb`
```bash
poetry run jupyter nbconvert --to notebook --execute notebooks/video_archive.ipynb \
    --output-dir outputs/notebooks --ExecutePreprocessor.timeout=900
```
- **Input:** `files.csv`, `chunks.parquet`, `sentences.parquet`, the search index. The first cell installs any
  missing packages and checks the data.
- **Output:** the run notebook with charts in `outputs/notebooks/` (or open it in VS Code / Jupyter and run all).
- **Check:** no errors (~1 min). Don't commit a notebook with outputs: they contain interview text.

### Transcription

#### `transcribe_video.py` (needs `./setup.sh`)
```bash
poetry run python src/scripts/transcribe_video.py "<path to a short video>.mp4" -o outputs/test-transcribe --translate
```
- **Input:** one video (only read). Options: `--language auto`, `--model`, `--max-words 7`.
- **Output:** `outputs/test-transcribe/<name>.srt` and `<name>_optimized.srt`.
- **Check:** open the `.srt`: sensible English lines with timestamps matching the video.

#### `add_videos.py` (Python only; used by the dashboard's Transcribe tab)
Test it through the dashboard: **Check video** → **Transcribe** → **🧠 Convert to embeddings**.
- **Input:** a video in the input folder.
- **Output:** `<output_dir>/transcripts/<video's folder>/`: `<name>.srt`, `<name>_optimized.srt`,
  `<name>.<language>.srt`; the index gains its chunks.
- **Check:** searching a phrase from the video finds it.

#### `whisper_output_splitter.py` (the original batch pipeline)
```bash
poetry run python src/scripts/whisper_output_splitter.py -a all -p <project.csv or a local folder of videos> -n 1 -d 60
```
- **Input:** `-p`: a project CSV, or (since the `whisper_tweaks` change on main) a folder of `.mp4` / `.wav`
  files, for which it writes a `default.csv` *into that folder*. Point it at a **local copy**, never at the
  Drive input folder. `-a` one of `all`, `create_project`, `extract_audio`, `extract_srt`, `optimize_srt`,
  `extract_word_confidence`; `-n 1 -d 60` = one project, first 60 s only (for testing).
- **Output:** audio and SRT files in each project's folder (or `-o <folder>`).
- `-e gemini` sends audio to Google: **only with approval**.

### Videos

All video scripts need ffmpeg and read the source videos (online-only Drive videos are downloaded first).

#### `cut_search.py`
```bash
poetry run python src/scripts/cut_search.py "hope for the future" -k 3 --dry-run              # safe: plan only
poetry run python src/scripts/cut_search.py "hope for the future" -k 3 --interviews-only --join
poetry run python src/scripts/cut_search.py --csv outputs/hope.csv --join                     # a saved search
```
- **Input:** a question, or a CSV from `search.py --csv` / the dashboard (edit `Start (s)` / `End (s)` or drop
  rows first). `--videos-dir <local copy>` cuts from an rsync'd copy and copies nothing.
- **Output:** source videos copied once to `outputs/source-videos/` (local disk); clips in
  `<output_dir>/search-clips/<question>-<date-time>/`: `clips/NN <speaker> mm-ss.mp4`, `clips.csv`, and with
  `--join` one joined `.mp4`.
- **Check:** each clip starts and ends on the answer, captions match the speech; `clips.csv` lists them in order.

#### `central_points.py`
```bash
poetry run python src/scripts/central_points.py -o outputs/central_points.csv
```
- **Input:** Q&A pairs + the embedding model; the central points list in the script; `--min-score 0.70`.
- **Output:** `outputs/central_points.csv`: one row per answer with its point, score, speaker, video and clip times.
- **Check:** sort by point; the top rows of each point clearly talk about it.

#### `generate_all_points.py` / `generate-all.sh`
```bash
poetry run python src/scripts/generate_all_points.py --dry-run                     # safe: plan + download size
poetry run python src/scripts/generate_all_points.py --points "<one point>"        # one point to test
./generate-all.sh            # all points in the background; --status, --log, --stop
```
- **Input:** central points (or `--master-csv <reviewed.csv>`), the source videos.
- **Output:** `<output_dir>/<point>/`: `<point>.mp4`, `clips/`, `<point>.srt`, `<point>_highlights.srt`,
  `<point>.mp3`, `clips.csv`. Progress in `.batch/state.json` (resumes).
- **Check:** the video plays with captions; `clips.csv` times match the clips.

#### `rerank_points.py`
```bash
poetry run python src/scripts/rerank_points.py status
poetry run python src/scripts/rerank_points.py export   "<point>"   # safe: prints the candidates with timings
poetry run python src/scripts/rerank_points.py template "<point>"   # writes a rerank.json to fill in
poetry run python src/scripts/rerank_points.py build    "<point>"
```
- **Input:** `<output_dir>/<point>/clips.csv` (from `generate_all_points.py`) and a filled-in `rerank.json`
  (format at the top of the script).
- **Output:** `<reranked_dir>/<point>/`: the video, `clips/`, `.srt`, `_highlights.srt`, `.mp3`, `clips.csv`,
  `rerank.csv` (every candidate with scores and reason).
- **Check:** the video has only the kept clips, in the `rerank.json` order.

#### `qa_longform.py` / `qa-all.sh`
```bash
poetry run python src/scripts/qa_longform.py list                    # safe: interviews in scope
poetry run python src/scripts/qa_longform.py plan  <interview>       # writes cuts.csv only
poetry run python src/scripts/qa_longform.py build <interview>
./qa-all.sh                                                          # all, in the background
```
- **Input:** an interview name from `list`; its source video.
- **Output:** `<qa_dir>/<collection>/<interview>/`: `<name> - Long form.mp4` / `.srt` / `.mp3`, `chapters/`,
  `cuts.csv` (edit it, then `build --force`), `chapters.txt` (YouTube chapters).
- **Check:** starts at the interviewer's introduction, off-camera talk is cut, chapters match the questions.

### Other tools

#### `llm_compare.py`
```bash
poetry run python src/scripts/llm_compare.py --models none reranker:Xenova/ms-marco-MiniLM-L-12-v2 \
    --questions "What is your hope for the future?" --k 50
```
- **Input:** questions; optionally `--gold-dir` (hand-made videos, a `cuts.csv` each) and `--rerank-dir`
  (reviewed points, a `rerank.csv` each). `ollama:<model>` needs Ollama running; `gemini:` / `openai:` need keys
  in `.env` and **approval** (they send transcripts out).
- **Output:** `outputs/llm-compare/<date-time>/report.md` plus each model's picks.
- **Check:** the report's tables have a row per model.

#### `google_drive.py` (needs Drive API sign-in: `credentials.json`)
```bash
poetry run python src/scripts/google_drive.py ls "<folder>"
poetry run python src/scripts/google_drive.py get "<path>" -o outputs/
```
- **Input:** a path inside the Drive root folder (`--root` or `DRIVE_ROOT_FOLDER` in `.env`).
- **Output:** a listing, a file's text (`cat`), or one downloaded file (`get`). Never writes to Drive.

#### `drive-make-local.sh`
```bash
./drive-make-local.sh "<path inside the input folder>"
```
- **Input:** paths relative to `content_dir`. **Output:** the files become available offline (only read).

#### `setup_gpu.sh`
```bash
./setup_gpu.sh --check      # safe: which GPU, and whether whisper uses it
```

#### Dashboard (`ui/app.py`)
Start it (setup step 3), then test each tab: **Transcribe** a short video, **Search** a question and download the
CSV, **Questions & answers** for *What is your hope for the future?*, send two rows to the **Video builder** and
**Generate video**.

---

## 4. Run any script in IPython

IPython is installed with `poetry install` (dev dependencies).

```bash
poetry run ipython
```

**Run a script like from the terminal** (its variables stay in the session afterwards):
```python
%run src/embeddings/search.py "hope for the future" -k 3
```

**Load a script's functions without running it** (`-n` skips its `main()`):
```python
%run -n src/scripts/central_points.py
DEFAULT_POINTS[:3]
```

**Import modules and call them** (add the source folders to the path once per session):
```python
import sys
sys.path[:0] = ["src", "src/scripts", "src/embeddings"]

from search import run_search                       # search → list of dicts (the CSV columns)
rows = run_search("hope for the future", k=5, content_type="interview")

from qa_pairs import load_pairs                     # every question + answer, as a DataFrame
pairs = load_pairs()
pairs.head()

import pandas as pd                                 # the pipeline's data
chunks = pd.read_parquet("src/clean_and_chunk/output/chunks.parquet")
sentences = pd.read_parquet("src/clean_and_chunk/output/sentences.parquet")
files = pd.read_csv("src/clean_and_chunk/output/files.csv")

from project_config import content_dir, output_dir  # your folders from config.toml
```

**Edit code and re-run without restarting:**
```python
%load_ext autoreload
%autoreload 2
```

Notes:
- Don't add `src/clean_and_chunk` to the path together with `src/embeddings`: both have a `config.py`.
  Use `%run -n src/clean_and_chunk/<file>.py` for those instead.
- Only one program can open the search index: stop the dashboard if `run_search` says it is locked.
- In VS Code, open any `.py` file and use **Run in Interactive Window**, or open the notebook and pick the
  Poetry environment as the kernel.

---

## 5. What's saved where

| What | Where | In git? |
|---|---|---|
| Your settings | `config.toml` | no |
| API keys (optional) | `.env` | no |
| Transcripts added from the dashboard | `<output>/transcripts/` (or the folder you chose) | no |
| Transcripts zip | `src/clean_and_chunk/data/` | no |
| Cleaned sentences + chunks | `src/clean_and_chunk/output/` | no |
| Search index | `src/embeddings/qdrant_data/` | no |
| Whisper models | `src/scripts/whisper.cpp/models/` | no |
| Embedding + reranker models | `~/.cache/fastembed` (in Docker: inside the container) | no |
| Copies of source videos (`cut_search.py`) | `outputs/source-videos/` | no |
| Generated videos / CSVs | `output_dir` (or `outputs/`) | no |
| Drive sign-in files (optional API) | `credentials.json`, `token.json` | no |

Everything here can be rebuilt (setup step 4) or regenerated. **Never commit interview content**; `.gitignore`
already excludes it.

---

## 6. Windows

Use Docker, started by hand (the `.sh` scripts need a Mac/Linux shell; they may work in Git Bash):

1. Create `config.toml` (setup step 2) **and** a file named `.env` next to `docker-compose.yml`:
   ```
   HOST_CONTENT_DIR=G:\Shared drives\<drive>\content
   HOST_OUTPUT_DIR=D:\reporter-tools-output
   ```
2. Start: `docker compose up --build -d` → http://localhost:8501 (stop: `docker compose down`).
3. Whisper models (once): `docker compose run --rm --no-deps app python docker/download_models.py`
4. Search index (make the transcripts available offline in Drive first):
   ```
   docker compose stop app
   docker compose run --rm --no-deps app python src/clean_and_chunk/make_srt_zip.py
   docker compose run --rm --no-deps app python src/clean_and_chunk/run.py
   docker compose run --rm --no-deps app python src/embeddings/index_chunks.py
   docker compose start app
   ```
Windows hasn't been tested yet.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `config.toml not found` / `content_dir is empty` | Setup step 2. |
| `content_dir doesn't exist` | Is Google Drive for Desktop running and signed in? Is the path right (single quotes)? |
| `Docker isn't running` | Start Docker Desktop and wait until it says running. |
| "Resource deadlock avoided" / "online-only" | The video is only in Drive's cloud. The app downloads it for you; if the download helper isn't running, run `./docker-up.sh` again. To download ahead: `./drive-make-local.sh "<path>"`, or right-click → *Make available offline*. |
| "can only save inside your output folder" | In Docker only the output folder is writable. Pick a folder inside it, or change `output_dir` and run `./docker-up.sh` again. |
| `Storage folder … is already accessed by another instance of Qdrant client` | Only one program can open the search index. Stop the other one and retry. |
| Search says "No transcript data yet" | Setup step 4. |
| A new transcript doesn't show up in search | **🧠 Convert to embeddings** in the Transcribe tab, or `./build-search-index.sh`. |
| Port 8501 already in use | `PORT=8502 ./docker-up.sh`, or `poetry run streamlit run ui/app.py --server.port 8502`. |
| Translations repeat the same line over and over | A known Whisper failure on unclear audio. Try a larger model, or set the language. |
| Mac went to sleep during `generate-all.sh` | Nothing is lost; it continues on wake. If something failed, run it again. |
