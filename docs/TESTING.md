# Testing every feature

Step-by-step commands to run each part of this repo and see it working, one feature at a time.
**New here? Start with [HOWTO.md](../HOWTO.md)** (setup + the normal workflow); this page is the detailed reference.
Run everything from the **repo root** (`reporter_tools/`) unless a step says otherwise.
Steps 5–7 are what `./build-search-index.sh` runs for you in one go.

| # | Feature | Needs Google Drive? |
|---|---|---|
| 0 | [Setup](#0-setup-once) | no |
| 1 | [Quick check (5 min, no Drive)](#1-quick-check-5-minutes-no-drive-needed) | no |
| 2 | [Transcribe one video](#2-transcribe-one-video) | optional |
| 3 | [Original CSV pipeline](#3-original-csv-pipeline-whisper_output_splitterpy) | no |
| 4 | [Read single files from Drive by path](#4-read-single-files-from-drive-by-path-google_drivepy) | yes (sign-in) |
| 5 | [Collect all SRTs from Drive into a zip](#5-collect-all-srts-from-drive-into-a-zip) | yes (Drive for Desktop) |
| 6 | [Clean and chunk the transcripts](#6-clean-and-chunk-the-transcripts) | no |
| 7 | [Embed chunks into Qdrant + search](#7-embed-chunks-into-qdrant-and-search) | no |
| 8 | [Streamlit dashboard (5 tabs)](#8-streamlit-dashboard) | Video builder reads videos from Drive |
| 8b | [GPU for whisper](#8b-gpu-for-whisper) | no |
| 9 | [Docker: the whole dashboard](#9-docker) | reads your Drive folder |
| 10 | [rclone backup script (dry run only)](#10-rclone-backup-script-dry-run-only) | yes |

---

## 0. Setup (once)

```bash
# Python packages
poetry install

# ffmpeg, whisper.cpp build, whisper large-v3 + VAD models (~3 GB, takes a while)
chmod +x setup.sh && ./setup.sh

# your Google Drive content folder (personal, git-ignored)
cp config.example.toml config.toml        # Windows: copy config.example.toml config.toml
poetry run python src/project_config.py   # shows the content folders it finds on your computer
```
Open `config.toml` and set `content_dir` to your path (single quotes), for example
`'~/Library/CloudStorage/GoogleDrive-you@hfunds.org/Shared drives/HFundsMarketing/content'` on Mac or
`'G:\Shared drives\HFundsMarketing\content'` on Windows. Run `poetry run python src/project_config.py`
again: it should end with `OK`. Every script and the dashboard read the folder from there.

Check:
```bash
poetry run python src/project_config.py
ffmpeg -version | head -1
ls src/scripts/whisper.cpp/main src/scripts/whisper.cpp/models/ggml-large-v3.bin src/scripts/whisper.cpp/models/ggml-silero-v6.2.0.bin
poetry run python -c "import qdrant_client, fastembed, streamlit; print('packages ok')"
```

---

## 1. Quick check (5 minutes, no Drive needed)

Runs every offline piece once, using whisper.cpp's sample clip and the transcripts zip already in
`src/clean_and_chunk/data/`. Outputs go to `/tmp/reporter_test` so nothing in the repo is changed.

```bash
T=/tmp/reporter_test && rm -rf $T && mkdir -p $T

# a) make an 11-second test video from whisper's sample audio
ffmpeg -loglevel error -f lavfi -i color=c=black:s=320x240:d=11 \
  -i src/scripts/whisper.cpp/samples/jfk.wav -c:v libx264 -c:a aac -shortest $T/jfk.mp4

# b) transcribe it  -> prints the paths of jfk.srt and jfk_optimized.srt
poetry run python src/scripts/transcribe_video.py $T/jfk.mp4 -o $T/srt
cat $T/srt/jfk.srt
#   expected: "And so, my fellow Americans, ask not what your country can do for you. ..."

# c) clean + chunk the transcripts zip
poetry run python src/clean_and_chunk/run.py --out $T/chunks
#   expected last lines: "... sentences -> ... chunks" and "done in ...s"

# d) search the embeddings (needs step 7 run once first)
poetry run python src/embeddings/search.py "what was the hardest part of leaving home?" -k 3
```

---

## 2. Transcribe one video

`src/scripts/transcribe_video.py`: video → audio → whisper.cpp → `.srt` + `_optimized.srt` (short lines).
The video is only read, never changed.

```bash
# a video in your Google Drive content folder (the one in config.toml)
CONTENT="$(poetry run python -c 'import sys; sys.path.insert(0, "src"); from project_config import content_dir; print(content_dir())')"
poetry run python src/scripts/transcribe_video.py "$CONTENT/<folder>/<video>.mp4" -o ~/Desktop/srt_out

# options
#   --language auto|en|ru|uk|ro    spoken language (default en)
#   --translate                    translate to English
#   --model ggml-large-v3.bin      whisper model in src/scripts/whisper.cpp/models/
#   --max-words 7                  words per line in the optimized SRT
#   --no-vad                       don't skip silence
```

From Python:
```python
import sys; sys.path.insert(0, "src/scripts")
from transcribe_video import transcribe

result = transcribe("/path/video.mp4", "out_dir", language="auto", translate=True)
print(result["srt"], result["optimized_srt"])
```

---

## 3. Original CSV pipeline (`whisper_output_splitter.py`)

Processes many videos listed in a CSV (see the main README). Run it **from `src/scripts`**.

```bash
cat > /tmp/reporter_test/transcribe.csv <<'EOF'
Source_File_Path,Source_File_Name,Subject_Name,Subject_Tag,Campaign
/tmp/reporter_test,jfk.mp4,JFK,Test,Demo
EOF

cd src/scripts
poetry run python whisper_output_splitter.py -a all -p /tmp/reporter_test/transcribe.csv -d 60
cd ../..
ls /tmp/reporter_test/jfk.mp4_Test_JFK_Demo/
#   expected: JFK_Test.mp4  JFK_Test.wav  JFK_Test.wav.srt  JFK_Test.wav_optimized.srt ...
```
(`-d 60` = only the first 60 seconds, handy for testing. The output folder name starts with the part of the
file name before the first `_`.)

---

## 4. Read single files from Drive by path (`google_drive.py`)

Fetches **one file at a time** from the company Drive by its path; nothing is synced. Read-only.

**One-time setup:** save the company's Google Cloud OAuth "Desktop app" client file as `credentials.json`
in the repo root. The first run opens a browser to sign in (saved to `token.json`, personal, git-ignored).
Optionally put `DRIVE_ROOT_FOLDER=<company folder link>` in `.env`.

```bash
cd src/scripts
poetry run python google_drive.py --root "<company folder link>" ls
poetry run python google_drive.py --root "<company folder link>" ls  "HearOurStories"
poetry run python google_drive.py --root "<company folder link>" cat "HearOurStories/<folder>/<file>.srt"
poetry run python google_drive.py --root "<company folder link>" get "HearOurStories/<folder>/<video>.mp4" -o ~/Desktop/
cd ../..
```

From Python:
```python
import sys; sys.path.insert(0, "src/scripts")
from google_drive import DriveFolder

drive = DriveFolder("<company folder link>")
print(drive.list("HearOurStories"))
text = drive.read_text("HearOurStories/<folder>/<file>.srt")   # in memory, nothing saved
path = drive.download("HearOurStories/<folder>/<video>.mp4")    # temp file, returns its path
print(drive.exists("HearOurStories/<folder>/<file>.srt"))
```

---

## 5. Collect all SRTs from Drive into a zip

`src/clean_and_chunk/make_srt_zip.py` finds every `*_optimized.srt` under your Drive content folder
(`content_dir` in `config.toml`) and zips them into `src/clean_and_chunk/data/`. Only reads from Drive.

```bash
# see what would go in the zip (writes nothing)
poetry run python src/clean_and_chunk/make_srt_zip.py --dry-run

# make the zip -> src/clean_and_chunk/data/optimized_srts_<date-time>.zip
poetry run python src/clean_and_chunk/make_srt_zip.py

# a different folder
poetry run python src/clean_and_chunk/make_srt_zip.py --src "/path/to/content"
```
Expected: a count per top folder (Diapers, HearOurStories, Partners, ...) and `Wrote ... .zip`.

---

## 6. Clean and chunk the transcripts

`src/clean_and_chunk/run.py` reads the **newest zip** in `src/clean_and_chunk/data/` and writes
`src/clean_and_chunk/output/` (rewritten each run). Details: `src/clean_and_chunk/README.md`.

```bash
poetry run python src/clean_and_chunk/run.py

# look at the results
ls src/clean_and_chunk/output/
head -20 src/clean_and_chunk/output/clean_text/*olga_survivor.txt     # readable cleaned transcript
poetry run python -c "
import pandas as pd
df = pd.read_parquet('src/clean_and_chunk/output/chunks.parquet')
print(len(df), 'chunks'); print(df[['chunk_id','speaker','role','start_hms','text']].head())"
```

---

## 7. Embed chunks into Qdrant and search

`src/embeddings/`: embeds every chunk with **nomic-embed-text-v1.5** (runs locally, no API key) and stores
it in **local Qdrant** at `src/embeddings/qdrant_data/` (no server needed). Details: `src/embeddings/README.md`.

> Stop the Streamlit dashboard first: only one program can open the local Qdrant folder at a time.

```bash
# embed + store (first run ~4 min on CPU and downloads the model once, ~550 MB)
poetry run python src/embeddings/index_chunks.py
#   expected: "757/757 embedded" ... "Done in ...s: 757 chunks in 'interview_chunks'"

# run it again: nothing to do
poetry run python src/embeddings/index_chunks.py
#   expected: "757 unchanged, 0 to embed"

# search
poetry run python src/embeddings/search.py "what was the hardest part of leaving home?"
poetry run python src/embeddings/search.py "help with diapers for the baby" -k 3 --role Mom
poetry run python src/embeddings/search.py "school" --collection HearOurStories --speaker Olga

# rebuild from scratch
poetry run python src/embeddings/index_chunks.py --recreate
```

From Python:
```python
import sys; sys.path.insert(0, "src/embeddings")
from embedder import Embedder
from qdrant_store import get_client
from search import search

client, embedder = get_client(), Embedder()
for hit in search(client, embedder, "nights in the shelter", k=5, role="Mom"):
    p = hit.payload
    print(round(hit.score, 3), p["title"], p["start_hms"], p["text"][:80])
client.close()
```

---

## 8. Streamlit dashboard

```bash
poetry run streamlit run ui/app.py
```
Opens http://localhost:8501.

**Tab "Transcribe video"**
1. In **Video**, paste a path inside your Drive content folder from `config.toml`
   (e.g. `HearOurStories/<folder>/<video>.mp4`; the folder is shown above the box),
   a full path (e.g. `/tmp/reporter_test/jfk.mp4` from step 1), or a Drive file link (needs step 4 setup).
2. Pick model / language / translate, click **Transcribe**, watch the progress bar.
3. Expected: a preview and two buttons, **Download SRT** and **Download optimized SRT**.
4. A wrong path shows "Transcription failed: No video at: ...".

**Tab "Search interviews"** (needs step 7 done)
1. Type a question, e.g. `what was the hardest part of leaving home?`, click **Search**.
2. Expected: "Matching moments" and "Videos" counts and a table with Score, Video, Speaker, Role,
   Collection, **Start**, **End**, Text.
3. Try the **Role** filter = Mom (only Moms' interviews), move **Minimum similarity** (lower = more results),
   switch **Sort** to "Video, then time", click **Download CSV**.
4. Start / End are times **in the source video**, so you can jump straight to them.
5. Tick a few rows (left edge of the table) and click **➕ Send N selected to Video builder**
   (or **➕ Send all**).

**Tab "Questions & answers"** (needs step 6 done; no Qdrant needed)
Everyone's answer to one question, from every interview where it (or a question meaning the same) was asked, even once.
1. Type a question, e.g. `What is your hope for the future?`, click **💬 Find answers**.
   The first search reads every question asked (~350) and takes ~15 s; after that it's instant.
2. Expected: "14 answers … from 13 people in 14 videos" and a table with Match, Speaker, Role, **Answer**,
   Question asked, Asked at, Answer at, Video. The answer comes first: the question is shown for reference.
3. **How close the question must be**: 0.75 default. Higher = only near-identical wording; lower = the broader topic
   (e.g. 0.65 also brings "What are your dreams…"). **Min. answer length** hides questions nobody really answered.
   **One answer per video** keeps the best match if the question was asked twice in one interview.
4. **⬇️ Download as CSV** gives the whole table.
5. Set **Question clip (s)** (default 10) and **Answer length (s)** (default 10–15), tick rows (or **Send all**), send
   to the Video builder. Each answer becomes one clip: up to 10 s of the question, ending where the answer starts, then
   the answer, ending where a sentence ends between 10 and 15 s (shorter only if the person said less; a speaker's own
   "What does it mean?" doesn't end their answer). Question clip 0 = answers only.
   Example: `How did you come to Moldova?` → 18 answers → Send all → Video builder → Generate.
6. **Where the question was asked** (second table, below the answers): every time the question was asked, with time,
   length and who it was asked to (also ones with short answers, or asked twice in a video). To open the video with
   one question and then play everyone's answers: send the answers with **Question clip (s) = 0**, tick one question
   here and click **⬆️ Add … to the START of the video** (or **⬇️ … to the END**). It adds just the question
   (a few seconds, never running into the answer). Reorder it in the Video builder like any other clip.

The same works from the command line:
```bash
poetry run python src/scripts/qa_pairs.py "What is your hope for the future?"   # answers, best match first
poetry run python src/scripts/qa_pairs.py --list                                  # every question found
```

**Tab "Central points"** (needs step 6 done; no Qdrant needed)
Every interview answer grouped by its **central point** (answer-driven), with the clip for each, as a master CSV.
1. Open **Central points … click to edit** to see the 12 points (e.g. "Someone helped us", "Hope & dreams for the
   future"). Edit a name or description, add a row, or delete one. Descriptions work best written the way a speaker
   would say it.
2. Click **🎯 Find central points**. The first run reads ~2,900 answer sentences (~2 min) and saves them to
   `src/clean_and_chunk/output/central_point_vectors.npz`; later runs take ~15 s.
   Expected: "182 answers matched to 12 central points" and a summary (answers, people, total answer time per point).
3. **How clearly it must make the point** (0.70): higher = fewer, clearer answers. **Question clip (s)** (10) and
   **Answer clip (s)** (10–15): the answer clip is cut around the sentence that makes the point, on sentence
   boundaries. **Skip internal meetings and English lessons** leaves out the Board meeting and Oleksii's lessons.
4. Master CSV table: filter by point, untick **include** to drop a clip, edit **highlight** (the on-screen
   "Name: point" line, e.g. `Irina: They took it all away from me`).
5. **⬇️ Download master CSV**: one row per answer with central point, rank, score, highlight, central sentence,
   question, question/answer clip times (hh:mm:ss and seconds), `video_drive_path`
   (`HFundsMarketing/content/…/x.mp4`), transcript path, full answer, include.

6. **Generate per central point** (below the table): one row per point with its clips, people, answer time, and how
   much still has to download from Google Drive (e.g. "⬇️ needs 18.8 GB from Drive"; ✅ when the videos are already on
   your computer). Files go to `output_dir` from `config.toml`
   (`…/qa-from-reporter-tools/sree/generated-videos/<central point>/`; `./outputs/` if not set; never inside `content`).
   - **📄 Generate CSV** → `clips.csv` (included rows, best first).
   - **🎬 Generate video** → downloads any cloud-only videos (progress shown), then makes:
     `<point>.mp4` (each question, then its answer, cut between words), `<point>.srt` (the transcript, timed to the
     video), `<point>_highlights.srt` ("Name: point" per answer), `<point>.mp3`, and `clips.csv` with each clip's
     `film_start` / `film_end`. Options: **Video size**, **Burn transcript into the video** (on by default; the .srt is always written too). **Interviewer's question**: once at the start (default) / none / before every answer. Each clip is also saved on its own in `<point>/clips/` (`01 Irina.mp4`, `01 Irina (question).mp4`, …); `clips.csv` lists them in `clip_files`.
     A point with videos already downloaded takes ~30 s; otherwise the download dominates (several GB per video).

Same from the command line:
```bash
poetry run python src/scripts/central_points.py -o central_points.csv     # prints the summary too
```

**All points at once, in the background** (on your computer, not Docker; keeps the Mac awake with `caffeinate`):
```bash
./generate-all.sh                 # start or resume: CSV + video for every point into output_dir
./generate-all.sh --status        # finished / running / failed per point + last log lines
./generate-all.sh --log           # follow the log (.batch/generate_all.log)
./generate-all.sh --stop          # stop; run ./generate-all.sh again later to carry on
poetry run python src/scripts/generate_all_points.py --dry-run          # plan + total download, changes nothing
./generate-all.sh --master-csv reviewed.csv                              # use a reviewed master CSV from the tab
```
Smallest downloads go first; each Drive video downloads once (~69 GB for all 12 points, ~2.5 h at 8 MB/s).
Finished points are remembered in `.batch/state.json` and skipped on the next run (`--force` redoes them).
Keep the Mac **plugged in with the lid open**: caffeinate can't stop sleep on battery or with the lid closed.
If it sleeps anyway, the job pauses and continues on wake.

**Tab "Video builder"** (needs `config.toml` set: it reads the videos from your Drive folder, read-only)
1. The moments you sent (from Search or Questions & answers) are listed in order. Each one shows ⚠️ if its video can't be found next to its transcript.
2. **↑ / ↓** move a moment, **✕** removes it, **Start (s) / End (s)** trim it (the time under each box is mm:ss).
3. Options: **Captions** on/off, **Cut between words** (on: transcript times are rounded to whole seconds, so each cut
   is moved to the nearest gap between words; checked with whisper: no stray words at the start or end), **Words per caption** (3–5 reads best), **Size** 720p or 1080p.
4. Click **🎬 Generate video**: each moment is cut from its video, captioned with the cleaned transcript, and
   all are joined in your order. Expected: a progress bar, then the video plays on the page and
   **⬇️ Download video** appears.
   Example: search `Christmas and holidays`, send all, keep 3, reorder, trim each to ~6 s, generate (~20 s).

Stop with `Ctrl+C`. (Stop it before running `index_chunks.py` again.)

The cutting/joining code is reusable on its own:
```python
import sys; sys.path.insert(0, "src/scripts")
from pathlib import Path
from montage import Clip, build_montage

clips = [Clip(Path("/tmp/reporter_test/jfk.mp4"), 0.0, 7.5,
              [(0.3, 7.5, "And so, my fellow Americans, ask not what your country can do for you.")])]
build_montage(clips, "/tmp/reporter_test/montage.mp4")   # 1280x720, captions burned in
```

---

## 8b. GPU for whisper

`setup_gpu.sh` makes transcription use your GPU (run `./setup.sh` first).

```bash
./setup_gpu.sh --check   # which GPU you have and whether whisper uses it now (changes nothing)
./setup_gpu.sh           # build + test + switch to a GPU version if needed
./setup_gpu.sh --cpu     # switch back to the normal build
```
- **Mac (Apple Silicon):** already uses the GPU (Metal); `--check` shows `whisper uses: metal`.
- **NVIDIA (Linux, or Windows inside WSL2):** builds a CUDA version into `whisper.cpp/build-gpu/`
  (needs the NVIDIA driver + CUDA toolkit; the script says what to install if missing).
- **Docker:** no GPU on Mac; for NVIDIA see the GPU note at the top of `Dockerfile`.

---

## 9. Docker

Runs the **5-tab dashboard** with everything installed inside the image (Python, packages, ffmpeg,
whisper.cpp, fonts). You only need **Docker Desktop** running.

**Order matters: set your Drive folder first, then start Docker.** A container can only see folders that
are connected when it starts, so the Drive folder can't be entered later inside the app.

**Mac / Linux**
```bash
# 1. Drive folder first (once): set content_dir in config.toml (see step 0)
cp config.example.toml config.toml           # if you don't have it yet, then edit content_dir
# 2. then start Docker
./docker-up.sh
```
It reads your Drive folder from `config.toml`, builds the image (first time ~4 min), downloads the whisper
models once if `setup.sh` wasn't run (~3 GB), starts the container and **waits until Streamlit answers**.
Expected last lines:
```
Waiting for Streamlit .
Dashboard is up:  http://localhost:8501
Stop it with:     ./docker-up.sh --stop
```
Open http://localhost:8501 and test the five tabs as in step 8 (in Docker the content folder shows as `/content`).

```bash
./docker-up.sh --logs     # follow the app's logs
./docker-up.sh --stop     # stop it
```

**Changing the Drive folder later:** edit `content_dir` in `config.toml`, then run `./docker-up.sh` again.
It restarts the container with the new folder connected (no rebuild; a few seconds).

**Videos that are only in Google Drive's cloud:** Drive for Desktop keeps most videos online-only (Finder shows a
cloud icon; 0 B on disk). When you click **🎬 Generate video**, those are downloaded first and the page shows
**"Downloading from Google Drive (1/2): <video> · 2.3 GB / 5.6 GB"**, then the video is built. Big originals take
a while (a 5.6 GB video took ~26 min), and later Generates reuse the downloaded copy.
Docker can't ask Drive to download, so `./docker-up.sh` also starts a small helper on your computer
(`docker/drive-helper.sh`, log in `.drive-requests/helper.log`; `./docker-up.sh --stop` stops it). It only reads
files. If it isn't running (e.g. after a reboot), the page says so: run `./docker-up.sh` again (no rebuild).
To download ahead of time instead: `./drive-make-local.sh "<path inside the Drive folder>"`, or in Finder
right-click → **Make available offline** (that also keeps Drive from removing the copy to free space).
Check free disk space first: originals are often 2–6 GB each.

**Windows:** Drive folder first: create a file named `.env` next to `docker-compose.yml` with your Drive
folder, then start Docker (to change it later: edit `.env`, run `docker compose up -d` again):
```
HOST_CONTENT_DIR=G:\Shared drives\HFundsMarketing\content
```
```bash
docker compose up --build -d
docker compose run --rm --no-deps app python docker/download_models.py   # once, if you have no whisper models
curl http://localhost:8501/_stcore/health                                # prints "ok" when it's up
```

**What is mounted (not built into the image)**
| On your computer | In the container |
|---|---|
| Drive content folder (from `config.toml`) | `/content` (**read-only**: videos are never changed) |
| `src/embeddings/qdrant_data/` (search index) | same path |
| `src/clean_and_chunk/data/` and `output/` | same paths |
| `src/scripts/whisper.cpp/models/` | same path |
| embedding model cache | Docker volume `model_cache` |

Notes
- The search index is shared with the scripts outside Docker. Stop the container (`./docker-up.sh --stop`)
  before running `index_chunks.py`, or run it inside:
  `docker compose run --rm app python src/embeddings/index_chunks.py`
- Whisper in Docker runs on the CPU (Docker can't use a Mac's GPU), so transcription is slower than outside Docker.
- Any script works inside too, e.g. `docker compose exec app python src/embeddings/search.py "school" -k 3`.
- Remove everything Docker made: `./docker-up.sh --stop && docker rmi reporter-tools && docker volume rm reporter_tools_model_cache`

---

## 10. rclone backup script (dry run only)

`rclone-content-all.sh` copies the whole Drive Content folder to a local folder, **one way only**
(Drive → computer). By default it only does a **dry run** (shows what would be copied, changes nothing).

Setup and full safety notes are at the top of the script (`brew install rclone`, `rclone config` with
scope **drive.readonly**). Test it with the dry run only:

```bash
./rclone-content-all.sh            # dry run: lists what would be copied, writes a log to ~/rclone-logs/
```
Only run `./rclone-content-all.sh --run` when you really want the full copy (it asks to confirm).

---

## Clean up after testing

```bash
rm -rf /tmp/reporter_test          # test video, SRTs, chunks
docker rmi reporter-tools          # if you built the image
```
Kept on purpose: `src/embeddings/qdrant_data/` (your search index) and `~/.cache/fastembed` (the model).

---

## Reranked videos

1. `poetry run python src/scripts/rerank_points.py status`: every generated point, with `json` / `video` if it has been reranked.
2. `... export "Trauma & mental health"`: each candidate with `Q` (question) and `*` (current clip) sentence marks and times.
3. `... build "Trauma & mental health"` → `<reranked_dir>/Trauma & mental health/` has the `.mp4`, `clips/`, `.srt`,
   `_highlights.srt`, `.mp3`, `clips.csv` (kept clips in film order, with `film_start`), `rerank.csv` (all candidates,
   `kept` yes/no, scores, reason) and the `rerank.json` it was built from.
4. Edit a `start`/`end` in `rerank.json`, build again → only that point changes; the `clips/` folder is replaced.
5. A `rerank.json` that names a candidate whose speaker no longer matches `clips.csv` (point regenerated) stops with a clear message.

---

## Long-form Q&A (YouTube)

1. `poetry run python src/scripts/qa_longform.py list`: 23 interviews (HearOurStories + Diapers), blocks and length each.
2. `... build DJ_Lina_Thriver --force` → `<qa_dir>/HearOurStories/20241126_Thriver_DJ_Lina_HearOurStories/`:
   the video starts at "Jag: Hi my name is Jag" (the rehearsal before it is gone), captions drawn on, 1920×1080.
3. `chapters.txt` starts with `00:00:00 Introduction`; `cuts.csv` lists each block with `film_start`/`film_end`
   and `pauses_removed_s`.
4. Set a block's `include` to `no` in `cuts.csv`, build with `--force` → that block is gone, the rest unchanged.
5. Pause removal: a 15 s silence between two sounds is cut to 1 s (tested on a synthetic clip; these interviews
   rarely have pauses that long).
