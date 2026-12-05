# How to set up Reporter Tools

This guide takes you from a fresh copy of the repo to a working dashboard at http://localhost:8501.
What the tool does and how it works: [README.md](README.md).

Steps: **1** get the code → **2** set your input and output folders → **3** start it → **4** build the search
index → **5** use it.

---

## 0. What you need

- **Your input folder:** the folder with the interview videos and their transcripts. Either
  - a Google Drive folder, through **Google Drive for Desktop** (signed in to the account that can see it), or
  - any folder on your computer.

  The app only reads from it. Nothing in it is ever changed.
- **One of:**
  - **Docker Desktop** (recommended; Mac, Windows or Linux). Everything else, all Python packages and the
    Whisper models, is installed inside the image for you.
  - **A Mac or Ubuntu machine** to install things directly (`./setup.sh` uses Homebrew / apt).
- **Disk space:** about 6 GB for the image and the Whisper models, plus room for videos you cut. Drive downloads
  each source video (often 2–6 GB) the first time it is used.

---

## 1. Get the code

```bash
git clone https://github.com/jsrawan-mobo/reporter_tools.git
cd reporter_tools
git checkout feature/poc-reporter-tools
```

---

## 2. Set your input and output folders: `config.toml`

```bash
cp config.example.toml config.toml        # Windows: copy config.example.toml config.toml
```

Open `config.toml` and set, under `[google_drive]`:

| Setting | What to put | Required? |
|---|---|---|
| `content_dir` | **Input:** the folder with the videos.<br>Mac (Drive): `'~/Library/CloudStorage/GoogleDrive-<you>/Shared drives/<drive>/content'`<br>Windows (Drive): `'G:\Shared drives\<drive>\content'`<br>Local: any folder, e.g. `'~/Videos/interviews'` | **yes** |
| `output_dir` | **Output:** where new transcripts, videos and CSVs go. Any folder you like (on Drive or local). Empty = `./outputs` in the repo. It must not be inside the input folder. | no |

Use **single quotes** around paths. Everything else (models, language, reranker, search settings) has working
defaults and is explained in the file.

**Finding a Drive folder's path on a Mac:** in Finder, right-click the folder, hold **Option**, choose
**Copy "…" as Pathname**, and paste it.
If Python/Poetry is installed, `poetry run python src/project_config.py` checks your settings.

`config.toml` is git-ignored, so your paths stay on your computer.

---

## 3. Start the dashboard

### Option A: Docker (recommended)

With Docker Desktop running:
```bash
./docker-up.sh
```
The first run builds the image and installs every package (~5 min), then downloads the Whisper models once
(~3 GB). Later runs take seconds. It ends with:
```
Dashboard is up:  http://localhost:8501
```
It also starts a small helper on your computer that downloads "online-only" Drive videos when the dashboard needs
them (Docker can't do that itself).

| | |
|---|---|
| Stop | `./docker-up.sh --stop` |
| Logs | `./docker-up.sh --logs` |
| Changed `config.toml`? | run `./docker-up.sh` again |
| Pulled new code? | run `./docker-up.sh` again (it rebuilds what changed) |
| Port 8501 taken? | `PORT=8502 ./docker-up.sh` |

Inside Docker the input folder is mounted **read-only**, and the app can only save inside your output folder.

### Option B: without Docker (Mac / Ubuntu)

```bash
./setup.sh                                   # once: ffmpeg, Python 3.12, Poetry, whisper.cpp + models (~3 GB)
poetry install                               # Python packages
poetry run streamlit run ui/app.py           # → http://localhost:8501
```
GPU for transcription: Macs use it automatically; on NVIDIA machines run `./setup_gpu.sh`.

---

## 4. Build the search index

The Search and Q&A tabs need the transcripts cleaned, chunked and embedded. One command:

```bash
./build-search-index.sh            # with Docker (Option A)
./build-search-index.sh --local    # without Docker (Option B)
```

It runs three steps:

1. **Collect** every `*_optimized.srt` in your input folder (plus any you added from the dashboard) into
   `src/clean_and_chunk/data/<date>.zip`.
2. **Clean and chunk** them → `src/clean_and_chunk/output/`.
3. **Embed** the chunks with `nomic-embed-text-v1.5` (local; the model downloads once, ~550 MB) into the
   search index → `src/embeddings/qdrant_data/`.

The first run takes about 5–10 minutes and ends with `Done in …s: <N> chunks in 'interview_chunks'`. In Docker the
dashboard is paused while the index is rebuilt and started again afterwards.

Run it again whenever new transcripts appear: only new or changed chunks are embedded.

| Option | Use it when |
|---|---|
| `--skip-zip` | reuse the last zip (e.g. one someone gave you) |
| `--recreate` | rebuild the index from scratch (e.g. after changing `embedding_model`) |

**A flat zip of transcripts** (all `.srt` files in one folder, e.g. a Drive download): give it its folder structure
back first, so each transcript's collection, date, speaker and video are known:
```bash
mkdir -p src/clean_and_chunk/data/originals && mv ~/Downloads/<the>.zip src/clean_and_chunk/data/originals/
poetry run python src/clean_and_chunk/restructure_zip.py src/clean_and_chunk/data/originals/<the>.zip
./build-search-index.sh --skip-zip --recreate
```
Files that can't be matched to a video go to an "Unsorted" collection; the match for every file is in the `.csv`
next to the new zip.

---

## 5. Use it

Open **http://localhost:8501**. Check the sidebar: it shows your input and output folders.

### 🎙️ Transcribe & translate (add a new video)

1. Paste the video's path (a full path, or one inside the input folder) and click **Check video**. It tells you whether
   the file exists, how long it is, whether it is still online-only in Drive, and whether it already has a
   transcript.
2. Choose the options: Whisper model, language (*Auto-detect* by default), words per subtitle line,
   *Translate to English* (on), *Also keep the original-language subtitles* (on).
3. Choose where to save: **Save to a folder** (the suggested folder is under your output folder, mirroring where
   the video is in the input folder; you can type another) or **Download only**.
4. Click **Transcribe**. A 1-hour video takes a while; the progress bar shows each pass.
   Saved files: `<video>.srt` (English), `<video>_optimized.srt` (used for search),
   `<video>.<language>.srt` (original language) and `<video>.json`.
5. Click **🧠 Convert to embeddings**: the new transcript is cleaned, chunked and added to the search index, and it
   shows up in Search right away. *Add everything saved in the output folder to search* → **🧠 Convert all to embeddings** does this for all of them at once.

### 🔎 Search interviews

Type a question, e.g. *what was the hardest part of leaving home?* The top 50 results are reranked
(*Rank* = embedding order, *Rerank* = the reranker's score; untick to see plain similarity order).
Tick *Interviews only* to hide other content. Filter by role or collection, download a CSV, or tick rows and send
them to the Video builder.

### 💬 Questions & answers

Type a question, e.g. *What is your hope for the future?* → one row per person with their answer, and a second
table with every place the question was asked (use one as the opening of a video).

### 🎬 Video builder

Reorder, trim or remove clips → **Generate video** → download. Online-only Drive videos are downloaded
automatically, with a progress bar.

---

## 6. Batch tools (optional, run on your computer)

### Search → clips from the terminal

```bash
poetry run python src/scripts/cut_search.py "What is your hope for the future?" -k 10 --interviews-only --join
poetry run python src/scripts/cut_search.py "hope for the future" --dry-run      # list videos + sizes only
poetry run python src/embeddings/search.py "hope for the future" -k 20 --csv hope.csv   # save, edit, then:
poetry run python src/scripts/cut_search.py --csv hope.csv --join                # also works with the dashboard's CSV
```
It copies each needed source video **once** to `outputs/source-videos/` (local disk; the original is only read,
never written or synced back), cuts every result into `clips/NN <speaker> mm-ss.mp4` with captions, and with
`--join` makes one video. Output: `<output_dir>/search-clips/<question>-<date-time>/` with `clips.csv`.
Already have the videos locally (e.g. an rsync of the input folder)? `--videos-dir <that folder>` copies nothing;
`--no-copy` cuts straight from the input folder. Other options: `--pad 1` (seconds around each clip),
`--no-snap`, `--no-captions`, `--size 1920x1080`, `--collection`, `--role`, `--speaker`.

### Videos for every central point

```bash
./generate-all.sh             # CSV + video per point into output_dir; resumes where it stopped
./generate-all.sh --status    # what's done
./generate-all.sh --log       # live log
./generate-all.sh --stop
```
It keeps the Mac awake (plug in the charger) and may download tens of GB from Drive the first time.
Options: `--question none|once|each`, `--no-burn-captions`, `--points "<name>" …`, `--force`.

### Reviewed ("reranked") videos

A reviewer (a person or an LLM) reads a point's candidates and writes `rerank.json`: which clips to keep, better
start/end times, the order, a highlight line and a score + reason per clip.
```bash
poetry run python src/scripts/rerank_points.py export   "<point>"   # candidates + every sentence's time
poetry run python src/scripts/rerank_points.py template "<point>"   # a rerank.json to fill in
poetry run python src/scripts/rerank_points.py build    "<point>"   # make the video (or: build --all)
poetry run python src/scripts/rerank_points.py status
```
Output goes to `reranked_dir` (default `<output_dir>/reranked`). The file format is at the top of the script.

### Long-form Q&A videos (one per interview, for YouTube)

The interviewer's questions and the full answers, with off-camera talk cut and long pauses shortened, captions
drawn on and chapters for YouTube.
```bash
./qa-all.sh                                               # all interviews in the background (resumes)
./qa-all.sh --status
poetry run python src/scripts/qa_longform.py list
poetry run python src/scripts/qa_longform.py plan  <interview>          # write cuts.csv to review
poetry run python src/scripts/qa_longform.py build <interview> --force  # rebuild after editing cuts.csv
```
Saved in `qa_dir` (default `<output_dir>/qa`). Set the interviewer's caption name in `[qa_longform] interviewer`.

### Compare LLMs and rerankers

```bash
ollama pull llama3.1:8b && ollama pull qwen2.5:7b          # once (https://ollama.com)
poetry run python src/scripts/llm_compare.py \
    --models none reranker:Xenova/ms-marco-MiniLM-L-12-v2 ollama:llama3.1:8b ollama:qwen2.5:7b \
    --gold-dir "<folder with hand-made videos>" --rerank-dir "<folder with reranked points>" \
    --questions "What is your hope for the future?"
```
- `--gold-dir`: hand-made videos (a `cuts.csv` each): how many hand-picked answers each contestant finds.
- `--rerank-dir`: hand-reviewed points (a `rerank.csv` each): does it keep and drop the same answers?
- `reranker:<model>+ollama:<model>`: the reranker picks the top 15, the LLM judges only those.
- Results: `outputs/llm-compare/<date-time>/report.md`.
- `gemini:<model>` / `openai:<model>` need `GEMINI_API_KEY` / `OPENAI_API_KEY` in a `.env` file in the repo
  root. They send transcripts to Google / OpenAI: **only with approval**.
- The dashboard keeps the search index open. Stop it, or copy `src/embeddings/qdrant_data` and pass
  `--qdrant-path <copy>`.

---

## 7. What's saved where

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
| Generated videos / CSVs | `output_dir` (or `outputs/`) | no |
| Drive sign-in files (optional API) | `credentials.json`, `token.json` | no |

Everything in this table can be rebuilt (step 4) or regenerated. **Never commit interview content**; `.gitignore`
already excludes it.

---

## 8. Windows

Use Docker (Option A), started by hand (the `.sh` scripts need a Mac/Linux shell; they may work in Git Bash):

1. Create `config.toml` (step 2) **and** a file named `.env` next to `docker-compose.yml`:
   ```
   HOST_CONTENT_DIR=G:\Shared drives\<drive>\content
   HOST_OUTPUT_DIR=D:\reporter-tools-output
   ```
2. Start: `docker compose up --build -d` → http://localhost:8501 (stop: `docker compose down`).
3. Whisper models (once): `docker compose run --rm --no-deps app python docker/download_models.py`
4. Search index (make the transcripts available offline in Drive first: right-click the folder →
   *Offline access* → *Available offline*):
   ```
   docker compose stop app
   docker compose run --rm --no-deps app python src/clean_and_chunk/make_srt_zip.py
   docker compose run --rm --no-deps app python src/clean_and_chunk/run.py
   docker compose run --rm --no-deps app python src/embeddings/index_chunks.py
   docker compose start app
   ```
Windows hasn't been tested yet.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `config.toml not found` / `content_dir is empty` | Step 2. |
| `content_dir doesn't exist` | Is Google Drive for Desktop running and signed in? Is the path right (single quotes)? |
| `Docker isn't running` | Start Docker Desktop and wait until it says running. |
| "Resource deadlock avoided" / "online-only" | The video is only in Drive's cloud. The app downloads it for you; if it says the download helper isn't running, run `./docker-up.sh` again. To download ahead: `./drive-make-local.sh "<path inside input>"`, or right-click → *Make available offline*. |
| "can only save inside your output folder" | In Docker only the output folder is writable. Pick a folder inside it, or change `output_dir` and run `./docker-up.sh` again. |
| `Storage folder … is already accessed by another instance of Qdrant client` | Only one program can open the search index. Stop the other one (the dashboard or another script) and retry. |
| Search says "No transcript data yet" | Step 4. |
| A new transcript doesn't show up in search | Click **🧠 Convert to embeddings** in the Transcribe tab, or run `./build-search-index.sh`. |
| Port 8501 already in use | `PORT=8502 ./docker-up.sh`, or `poetry run streamlit run ui/app.py --server.port 8502`. |
| Translations repeat the same line over and over | A known Whisper failure on unclear audio. Try a larger model, or set the language instead of Auto-detect. |
| Mac went to sleep during `generate-all.sh` | Nothing is lost; it continues on wake. If something failed, run it again. |
