# How to set up and use Reporter Tools

Reporter Tools turns HFunds interview videos on Google Drive into searchable transcripts and short edited videos.
It runs as a dashboard in your browser (http://localhost:8501) with five tabs:

| Tab | What it does |
|---|---|
| 🎙️ Transcribe video | A video from Drive → whisper → `.srt` subtitles to download |
| 🔎 Search interviews | Ask a question in plain English → every matching moment, with video timestamps |
| 💬 Questions & answers | A question → everyone who was asked it, and their answers |
| 🎯 Central points | Every answer grouped by the point it makes → master CSV + one video per point, saved to Drive |
| 🎬 Video builder | Clips from the other tabs → reorder / trim → one video with captions |

This page gets you from a fresh copy of the repo to a working dashboard. Feature-by-feature details are in
[docs/TESTING.md](docs/TESTING.md).

---

## 0. What you need

- **Google Drive for Desktop**, signed in with your `@hfunds.org` account, showing
  *Shared drives › HFundsMarketing*. All videos and transcripts are read from there; nothing in it is ever changed.
- **One of:**
  - **Docker Desktop** (recommended; Mac, Windows or Linux): everything else is inside the image.
  - **A Mac or Ubuntu machine** to install things directly (`./setup.sh` uses Homebrew / apt).
- **Disk space:** ~6 GB for the Docker image and the whisper models, plus room for any videos you cut
  (Drive downloads each source video, often 2–6 GB, the first time it's used).

---

## 1. Get the code

```bash
git clone https://github.com/jsrawan-mobo/reporter_tools.git
cd reporter_tools
git checkout feature/poc-reporter-tools
```

---

## 2. Your settings: `config.toml` (the only file you edit)

```bash
cp config.example.toml config.toml        # Windows: copy config.example.toml config.toml
```

Open `config.toml` and set, under `[google_drive]`:

| Setting | What to put | Required? |
|---|---|---|
| `content_dir` | The HFundsMarketing **content** folder on your computer.<br>Mac: `'~/Library/CloudStorage/GoogleDrive-you@hfunds.org/Shared drives/HFundsMarketing/content'`<br>Windows: `'G:\Shared drives\HFundsMarketing\content'` | **yes** |
| `output_dir` | Where generated videos / CSVs go, e.g. your own folder under `campaigns/…/qa-from-reporter-tools/<you>/generated-videos`. Empty = `./outputs` in the repo. Must not be inside `content`. | no |

Everything else (embedding model, Qdrant, whisper model/language, Drive API) has working defaults and is
explained in the file. Use **single quotes** around paths.

**Finding your content folder on a Mac:** in Finder open *Google Drive › Shared drives › HFundsMarketing*,
right-click **content**, hold **Option**, choose **Copy "content" as Pathname**, and paste it.
If Python/Poetry is installed, `poetry run python src/project_config.py` lists the folders it finds and checks your settings.

`config.toml` is git-ignored: your paths stay on your computer.

---

## 3. Start the dashboard

### Option A: Docker (recommended)

With Docker Desktop running:
```bash
./docker-up.sh
```
The first run builds the image (~5 min) and downloads the whisper models once (~3 GB); later runs take seconds.
It ends with:
```
Dashboard is up:  http://localhost:8501
```
It also starts a small helper on your computer that downloads videos from Drive when the dashboard needs them
(Docker can't do that itself).

| | |
|---|---|
| Stop | `./docker-up.sh --stop` |
| Logs | `./docker-up.sh --logs` |
| Changed `config.toml`? | run `./docker-up.sh` again (no rebuild) |
| Port 8501 taken? | `PORT=8502 ./docker-up.sh` |

### Option B: without Docker (Mac / Ubuntu)

```bash
./setup.sh                                   # ffmpeg, Python 3.12, Poetry, whisper.cpp + models (~3 GB); once
poetry install
poetry run streamlit run ui/app.py           # → http://localhost:8501
```
GPU for transcription: Macs use the GPU automatically; on NVIDIA machines run `./setup_gpu.sh`.

---

## 4. Build the search data (embeddings)

The Search, Q&A and Central points tabs need the transcripts cleaned, chunked and embedded. One command:

```bash
./build-search-index.sh            # with Docker (Option A)
./build-search-index.sh --local    # without Docker (Option B)
```

It runs three steps and prints each:

1. **Collect** every `*_optimized.srt` from your Drive content folder into `src/clean_and_chunk/data/<date>.zip`
   (Google Drive downloads the transcripts first; they're small).
2. **Clean and chunk** them into sentences and chunks → `src/clean_and_chunk/output/`.
3. **Embed** the chunks with `nomic-embed-text-v1.5` (runs locally, no API key; the model downloads once,
   ~550 MB) into a local Qdrant index → `src/embeddings/qdrant_data/`.

First run: about 5–10 minutes. Expected end: `Done in …s: 757 chunks in 'interview_chunks'` (the number grows
with new interviews). The dashboard is paused while the index is rebuilt and started again afterwards.

**Run it again whenever new interviews are transcribed**: only new or changed chunks are embedded.
Options: `--skip-zip` (reuse the last zip), `--recreate` (rebuild the index from scratch, e.g. after changing
`embedding_model` in `config.toml`).

---

## 5. Use it

Open **http://localhost:8501**.

- **🔎 Search interviews:** type e.g. *what was the hardest part of leaving home?* Filter by role or collection,
  download a CSV, or tick rows and send them to the Video builder.
- **💬 Questions & answers:** type e.g. *What is your hope for the future?* → one row per person with their answer.
  A second table lists every place the question was asked (add one as the opening of a video).
- **🎯 Central points:** click **Find central points** (first time ~2 min). Review the master table (untick
  *include* to drop a clip, edit the *highlight* line), then per point: **📄 Generate CSV** / **🎬 Generate video**.
  Each point gets a folder in `output_dir` with `<point>.mp4` (answers best first, transcript drawn on),
  `clips/` (every clip of that video as its own file: `01 Irina.mp4`, …), `<point>.srt` (transcript),
  `<point>_highlights.srt` ("Name: point"), `<point>.mp3` and `clips.csv` (with Drive paths and times).
  *Interviewer's question*: **once** at the start (default), **none**, or before **each** answer.
- **🎬 Video builder:** reorder / trim / remove clips, **Generate video**, download it.
- **🎙️ Transcribe video:** paste a path inside the content folder (e.g. `HearOurStories/<folder>/<video>.mp4`).

Videos that are still "online only" in Drive are downloaded automatically when you click Generate, with a progress bar.

### All central points at once (runs in the background)

```bash
./generate-all.sh             # CSV + video for every point into output_dir; resumes where it stopped
./generate-all.sh --status    # what's done
./generate-all.sh --log       # live log
./generate-all.sh --stop
```
This runs on your computer (not in Docker), keeps the Mac awake while it works (plug in the charger and keep
the lid open), and can download tens of GB from Drive the first time (several hours). A reviewed master CSV
from the Central points tab can be used with `./generate-all.sh --master-csv reviewed.csv`. Other options:
`--question none|once|each`, `--no-burn-captions`, `--points "<name>" …`, `--force` (redo finished points).

### Reranked videos (a reviewer picks the best clips)

The automatic match finds answers that are *on topic*; it doesn't know which are *good*, and its 10–15 s
window can miss the best line. Reranking is a review pass: someone (a person, or an LLM) reads each point's
candidates with their sentence timings and writes `rerank.json`: which clips to keep, a better start/end,
the order of the film, a highlight line, an opening question, and a score + reason for every clip.

```bash
poetry run python src/scripts/rerank_points.py export "Someone helped us"    # candidates + every sentence's time
poetry run python src/scripts/rerank_points.py template "Someone helped us"  # a rerank.json to fill in
poetry run python src/scripts/rerank_points.py build "Someone helped us"     # make the video
poetry run python src/scripts/rerank_points.py build --all                   # every point with a rerank.json
poetry run python src/scripts/rerank_points.py status
```
Output goes to `reranked_dir` (config.toml; default `<output_dir>/reranked`): the same files as a generated
point, plus `rerank.json` (the decisions: edit and rebuild) and `rerank.csv` (every candidate, kept or
dropped, with its scores and reason). The file format is described at the top of `rerank_points.py`.

### Long-form Q&A videos for YouTube (one per interview)

Raw cuts of the interviewer's questions and the full answers, unlimited length, for the **HearOurStories** and
**Diapers** interviews: from the interviewer's on-camera intro ("Hi, my name is Jag…", so rehearsals are skipped)
to the last answer, with off-camera talk ("one second", "let's start again", "I will stop the video") cut out and
every pause longer than 10 s shortened to 1 s. Captions are drawn on, with "Jag:" / "<name>:" on each question
and answer.

```bash
./qa-all.sh                      # all interviews in the background (resumes; skips finished ones)
./qa-all.sh --status             # which have a video
poetry run python src/scripts/qa_longform.py list
poetry run python src/scripts/qa_longform.py plan  Tanya_Mom            # just write cuts.csv to review
poetry run python src/scripts/qa_longform.py build Tanya_Mom --force    # rebuild after editing cuts.csv
```
Saved in `qa_dir` (config.toml) as `<collection>/<interview folder>/`: `<name> - Long form.mp4` (1920×1080), `chapters/` (each chapter as its own video, cut at the `chapters.txt` times; edit that file and run `qa_longform.py chapters <name>` to re-split),
`.srt`, `.mp3`, `cuts.csv` (the blocks: set `include` to `no` or change `start_s`/`end_s`, then rebuild with
`--force`) and `chapters.txt` (YouTube chapters: a draft, check before posting). The interviewer's name is
`[qa_longform] interviewer` in config.toml.

---

## 6. What's saved where (and what's private)

| What | Where | In git? |
|---|---|---|
| Your settings | `config.toml` | no (ignored) |
| Transcripts zip | `src/clean_and_chunk/data/` | no: interview content |
| Cleaned sentences + chunks | `src/clean_and_chunk/output/` | no: interview content |
| Search index | `src/embeddings/qdrant_data/` | no: interview content |
| Whisper models | `src/scripts/whisper.cpp/models/` | no |
| Generated videos / CSVs | `output_dir` (or `outputs/`) | no |
| Reranked videos + decisions | `reranked_dir` (or `outputs/reranked/`) | no |
| Long-form Q&A videos | `qa_dir` (or `outputs/qa/`) | no |
| Background-run log / progress | `.batch/` | no |
| Drive sign-in files (optional API) | `credentials.json`, `token.json` | no |

Everything in the "no" rows can be rebuilt (step 4) or regenerated. **Never commit interview content**: the
`.gitignore` already excludes it. Source videos on Drive are only ever read.

---

## 7. Windows

Use Docker (Option A), but start it by hand (the `.sh` scripts need a Mac/Linux shell; in Git Bash they may work):

1. Create `config.toml` (step 2) **and** a file named `.env` next to `docker-compose.yml`:
   ```
   HOST_CONTENT_DIR=G:\Shared drives\HFundsMarketing\content
   HOST_OUTPUT_DIR=G:\Shared drives\HFundsMarketing\campaigns\...\generated-videos
   ```
2. Start: `docker compose up --build -d` → http://localhost:8501 (stop: `docker compose down`).
3. Whisper models (once): `docker compose run --rm --no-deps app python docker/download_models.py`
4. Search data (make the transcripts available offline in Drive first: right-click the content folder →
   *Offline access* → *Available offline*, or open the files once):
   ```
   docker compose stop app
   docker compose run --rm --no-deps app python src/clean_and_chunk/make_srt_zip.py
   docker compose run --rm --no-deps app python src/clean_and_chunk/run.py
   docker compose run --rm --no-deps app python src/embeddings/index_chunks.py
   docker compose start app
   ```
Windows hasn't been tested yet; the Docker parts are the same as on a Mac.

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `config.toml not found` / `content_dir is empty` | Step 2. |
| `content_dir doesn't exist` | Is Google Drive for Desktop running and signed in? Is the path right (single quotes)? |
| `Docker isn't running` | Start Docker Desktop and wait until it says running. |
| "Resource deadlock avoided" / "online-only" | The video is still only in Drive's cloud. Generate downloads it for you; if it says the download helper isn't running, run `./docker-up.sh` again. To download ahead: `./drive-make-local.sh "<path inside content>"` or Finder → right-click → *Make available offline*. |
| `Storage folder … is already accessed by another instance of Qdrant client` | Only one program can open the local search index. Stop the other one (the dashboard, or another `index_chunks.py`) and retry; `./build-search-index.sh` does this for you in Docker. |
| Search / Q&A tab says "No transcript data yet" | Step 4. |
| Port 8501 already in use | `PORT=8502 ./docker-up.sh` (Docker) or `poetry run streamlit run ui/app.py --server.port 8502`. |
| Mac went to sleep during `generate-all.sh` | Nothing is lost: it continues on wake. If something failed, run `./generate-all.sh` again. |

---

## Repo map

```
config.example.toml        settings template → copy to config.toml
HOWTO.md                   this page            docs/TESTING.md   every feature, step by step
docker-up.sh               start the dashboard in Docker       build-search-index.sh   step 4
generate-all.sh            all central points in the background
src/scripts/rerank_points.py   reviewed ("reranked") version of a point's video
qa-all.sh / src/scripts/qa_longform.py   long-form Q&A video per interview (YouTube)
drive-make-local.sh        download Drive videos ahead of time
setup.sh / setup_gpu.sh    install without Docker / GPU whisper
ui/app.py                  the dashboard
src/project_config.py      reads config.toml (content_dir, output_dir, setting())
src/clean_and_chunk/       transcripts → cleaned sentences + chunks
src/embeddings/            chunks → embeddings → Qdrant; search
src/scripts/               libraries + CLIs: transcribe_video, montage (cut/join), qa_pairs, central_points,
                           point_video, rerank_points, drive_local (Drive downloads), google_drive (Drive API)
docker/                    Dockerfile helpers (Drive download helper, model download, config reader)
index.py, pages/           the original Streamlit app (CSV pipeline, see README)
```
