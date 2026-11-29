"""Reporter tools dashboard.

  Tab 1  Transcribe:    a video from Google Drive -> whisper -> SRT to download
  Tab 2  Search:        a question -> Qdrant -> every matching moment, with timestamps
  Tab 3  Q & A:         a question -> everyone who was asked it -> their answers (question + answer clips)
  Tab 4  Central points: every answer grouped by its central point -> review -> master CSV (Drive paths)
  Tab 5  Video builder: moments sent from tabs 2 and 3 -> reorder / trim / delete -> one video with captions

Run from the repo root:
  poetry run streamlit run ui/app.py
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

# The search model's tokenizer warns every time ffmpeg/whisper start as subprocesses; harmless.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd
import streamlit as st

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "scripts"))     # transcribe_video, google_drive
sys.path.insert(0, str(REPO / "src" / "embeddings"))  # config, embedder, qdrant_store
sys.path.append(str(REPO / "src"))                     # project_config

from project_config import ConfigError, content_dir  # noqa: E402

# Relative video paths are looked up in your Google Drive content folder (content_dir in config.toml).
try:
    CONTENT_ROOT, CONTENT_ERROR = content_dir(), None
except ConfigError as exc:
    CONTENT_ROOT, CONTENT_ERROR = None, str(exc)

LANGUAGES = {"English": "en", "Auto-detect": "auto", "Russian": "ru", "Ukrainian": "uk", "Romanian": "ro"}

st.set_page_config(page_title="Reporter Tools", page_icon="🎬", layout="wide")
st.title("Reporter Tools")
transcribe_tab, search_tab, qa_tab, points_tab, builder_tab = st.tabs(
    ["🎙️ Transcribe video", "🔎 Search interviews", "💬 Questions & answers", "🎯 Central points", "🎬 Video builder"]
)
st.session_state.setdefault("reel", [])  # moments sent from tab 2 to tab 3, in order


def hms(seconds) -> str:
    seconds = int(round(float(seconds or 0)))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h:02}:{m:02}:{s:02}" if h else f"{m:02}:{s:02}"


# =============================================================== tab 1: transcribe
def resolve_video(value: str, work_dir: Path) -> Path:
    """A full path, a path inside the content folder, or a Google Drive file link."""
    value = value.strip().strip('"').strip("'")
    if value.startswith(("http://", "https://")):
        from google_drive import DriveFolder  # needs credentials.json (see src/scripts/google_drive.py)

        return DriveFolder(value).download(value, work_dir)
    path = Path(value).expanduser()
    if not path.is_absolute():
        if CONTENT_ROOT is None:
            raise ConfigError(f"Can't look up a relative path. {CONTENT_ERROR}")
        path = CONTENT_ROOT / value
    if not path.is_file():
        raise FileNotFoundError(f"No video at: {path}")
    return path


with transcribe_tab:
    import transcribe_video as tv

    st.write("Turn a video into subtitles with whisper. The video is only read; nothing is written to Drive.")
    if CONTENT_ERROR:
        st.warning(f"Paths inside the Drive content folder won't work yet. {CONTENT_ERROR}\n\n"
                   "Full paths still work. Restart the app after editing config.toml.")
    else:
        where = "your Drive folder, mounted by Docker" if os.environ.get("CONTENT_DIR") else "from config.toml"
        st.caption(f"Content folder: `{CONTENT_ROOT}`  ({where})")
    video_input = st.text_input(
        "Video",
        placeholder="HearOurStories/20241107_Survivor_Olga_HearOurStories/Olga.mp4",
        help="A path inside your Drive content folder (config.toml), a full path, or a Google Drive file link.",
    )
    models = tv.available_models()
    col1, col2, col3, col4 = st.columns([2, 2, 1, 1])
    model = col1.selectbox("Whisper model", models, index=models.index(tv.DEFAULT_MODEL) if tv.DEFAULT_MODEL in models else 0)
    language = col2.selectbox("Spoken language", list(LANGUAGES))
    translate = col3.checkbox("Translate to English", help="Whisper translates speech in other languages to English.")
    max_words = col4.number_input("Words per line", 3, 15, 7, help="For the optimized SRT")

    if st.button("Transcribe", type="primary", disabled=not models):
        if not video_input.strip():
            st.error("Enter a video path or link.")
        else:
            work_dir = Path(tempfile.mkdtemp(prefix="transcribe_"))
            try:
                with st.status("Transcribing…", expanded=True) as status:
                    st.write("Finding the video…")
                    video = resolve_video(video_input, work_dir)
                    st.write(f"Video: `{video}`")
                    bar = st.progress(0, text="Whisper progress")
                    log = st.empty()
                    lines: list[str] = []

                    def on_log(line: str):
                        lines.append(line)
                        log.code("\n".join(lines[-8:]), language=None)

                    result = tv.transcribe(
                        video, work_dir, model=model, language=LANGUAGES[language], translate=translate,
                        max_words=int(max_words),
                        on_progress=lambda p: bar.progress(min(p, 100), text=f"Whisper progress: {p}%"),
                        on_log=on_log,
                    )
                    st.session_state["transcript"] = {
                        "name": video.stem,
                        "srt": result["srt"].read_bytes(),
                        "optimized": result["optimized_srt"].read_bytes(),
                    }
                    status.update(label="Done", state="complete")
            except Exception as exc:  # noqa: BLE001 - show any failure in the page
                st.error(f"Transcription failed: {exc}")

    if "transcript" in st.session_state:
        t = st.session_state["transcript"]
        st.subheader(t["name"])
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download SRT", t["srt"], f"{t['name']}.srt", "application/x-subrip")
        d2.download_button("⬇️ Download optimized SRT", t["optimized"], f"{t['name']}_optimized.srt",
                           "application/x-subrip", help=f"Short lines, like the main pipeline")
        st.text_area("Preview", t["srt"].decode("utf-8", errors="replace"), height=300)


# =============================================================== tab 2: search
@st.cache_resource(show_spinner="Opening Qdrant…")
def qdrant_client():
    from qdrant_store import get_client

    return get_client()


@st.cache_resource(show_spinner="Loading the embedding model…")
def embedder():
    from embedder import Embedder

    return Embedder()


@st.cache_data(ttl=600, show_spinner=False)
def facet_values(collection: str) -> dict[str, list[str]]:
    """Distinct collection / role / speaker values, for the filters."""
    values = {"collection": set(), "role": set(), "speaker": set()}
    offset = None
    while True:
        points, offset = qdrant_client().scroll(
            collection, limit=1000, offset=offset, with_vectors=False, with_payload=list(values)
        )
        for p in points:
            for key in values:
                if p.payload.get(key):
                    values[key].add(p.payload[key])
        if offset is None:
            return {k: sorted(v) for k, v in values.items()}


with search_tab:
    import config as EC
    from qdrant_client import models

    try:
        client = qdrant_client()
        ready = client.collection_exists(EC.COLLECTION)
    except Exception as exc:  # noqa: BLE001
        ready = False
        st.error(
            f"Can't open Qdrant: {exc}\n\nThe local Qdrant folder can only be opened by one program at a time. "
            "Stop `index_chunks.py` (or other apps using it) and reload."
        )
    if not ready:
        st.info("No embeddings yet. Run:  `poetry run python src/embeddings/index_chunks.py`")
    else:
        total = client.count(EC.COLLECTION, exact=True).count
        st.write(f"Ask a question in plain English. Searches {total} moments from the interviews by meaning.")
        facets = facet_values(EC.COLLECTION)

        with st.form("search"):
            question = st.text_input("Question", placeholder="e.g. What was the hardest part of leaving home?")
            f1, f2, f3 = st.columns(3)
            collections = f1.multiselect("Collection", facets["collection"])
            roles = f2.multiselect("Role", facets["role"])
            speakers = f3.multiselect("Speaker", facets["speaker"])
            s1, s2 = st.columns(2)
            min_score = s1.slider("Minimum similarity", 0.30, 0.90, 0.55, 0.01,
                                  help="Lower = more moments, looser matches. Check the Score column and adjust.")
            limit = s2.number_input("Max results", 10, 2000, 200, step=10)
            submitted = st.form_submit_button("Search", type="primary")

        if submitted and question.strip():
            conditions = [
                models.FieldCondition(key=key, match=models.MatchAny(any=chosen))
                for key, chosen in (("collection", collections), ("role", roles), ("speaker", speakers))
                if chosen
            ]
            with st.spinner("Searching…"):
                hits = client.query_points(
                    EC.COLLECTION,
                    query=embedder().embed_query(question).tolist(),
                    limit=int(limit),
                    score_threshold=min_score,
                    with_payload=True,
                    query_filter=models.Filter(must=conditions) if conditions else None,
                ).points
            rows = []
            for h in hits:
                p = h.payload
                # Times in the actual video file: source_start is where the chunk begins in the source
                # (start/end are on the cleaned document's timeline and can be offset from the video).
                video_start = float(p.get("source_start") if p.get("source_start") is not None else p.get("start") or 0)
                video_end = video_start + float(p.get("end") or 0) - float(p.get("start") or 0)
                rows.append({
                    "Score": round(h.score, 3),
                    "Video": p.get("title"),
                    "Speaker": p.get("speaker"),
                    "Role": p.get("role"),
                    "Collection": p.get("collection"),
                    "Start": hms(video_start),
                    "End": hms(video_end),
                    "Text": p.get("text"),
                    "Date": p.get("date"),
                    "Source": p.get("source_file"),
                    "Start (s)": round(video_start, 2),
                    "End (s)": round(video_end, 2),
                    "Chunk": p.get("chunk_id"),
                })
            st.session_state["search_results"] = (question, rows)
        elif submitted:
            st.error("Type a question.")

        if "search_results" in st.session_state:
            question, rows = st.session_state["search_results"]
            if not rows:
                st.info(f"No moments above the similarity threshold for “{question}”. Try lowering it.")
            else:
                df = pd.DataFrame(rows)
                m1, m2 = st.columns(2)
                m1.metric("Matching moments", len(df))
                m2.metric("Videos", df["Video"].nunique())
                order = st.radio("Sort", ["Best match", "Video, then time"], horizontal=True)
                if order != "Best match":
                    df = df.sort_values(["Video", "Start (s)"], kind="stable")
                slug = re.sub(r"[^a-z0-9]+", "_", question.lower()).strip("_")[:40] or "search"
                st.download_button("⬇️ Download CSV", df.to_csv(index=False).encode("utf-8-sig"),
                                   f"moments_{slug}.csv", "text/csv")
                df = df.reset_index(drop=True)
                st.caption("Tick rows (left edge) and send them to the 🎬 Video builder tab, or send all.")
                table = st.dataframe(
                    df.drop(columns=["Start (s)", "End (s)", "Chunk"]),
                    hide_index=True, width="stretch",
                    on_select="rerun", selection_mode="multi-row", key="results_table",
                    column_config={
                        "Text": st.column_config.TextColumn(width="large"),
                        "Score": st.column_config.NumberColumn(format="%.3f"),
                    },
                )
                picked = table.selection.rows if table is not None else []

                def send_to_builder(selected: pd.DataFrame) -> int:
                    have = {item["id"] for item in st.session_state["reel"]}
                    added = 0
                    for _, r in selected.iterrows():
                        if r["Chunk"] in have:
                            continue
                        st.session_state["reel"].append({
                            "id": r["Chunk"], "title": r["Video"], "speaker": r["Speaker"], "role": r["Role"],
                            "text": r["Text"], "source_file": r["Source"],
                            "start": float(r["Start (s)"]), "end": float(r["End (s)"]),
                        })
                        added += 1
                    return added

                b1, b2, _ = st.columns([1.3, 1, 3])
                if b1.button(f"➕ Send {len(picked)} selected to Video builder", disabled=not picked):
                    n = send_to_builder(df.iloc[picked])
                    st.success(f"Added {n} moment(s). Open the 🎬 Video builder tab.")
                if b2.button(f"➕ Send all {len(df)}"):
                    n = send_to_builder(df)
                    st.success(f"Added {n} moment(s). Open the 🎬 Video builder tab.")


@st.cache_data(show_spinner=False)
def load_sentences(path: str, mtime: float) -> pd.DataFrame:
    """Cleaned, timed sentences from clean_and_chunk (used as captions)."""
    return pd.read_parquet(path, columns=["source_file", "source_start", "start", "end", "text", "is_filler"])


def captions_for(sentences: pd.DataFrame, source_file: str, start: float, end: float) -> list:
    """[(start, end, text)] in video seconds for the sentences spoken between start and end."""
    s = sentences[sentences["source_file"] == source_file]
    s = s[~s["is_filler"]]
    begin = s["source_start"]
    finish = begin + (s["end"] - s["start"])
    s = s[(finish > start) & (begin < end)]
    return [(float(b), float(b + (e - a)), t) for b, a, e, t in zip(s["source_start"], s["start"], s["end"], s["text"])]


def download_from_drive(videos, status) -> None:
    """Download any of these videos that are still only in Google Drive's cloud, with a progress bar each."""
    from drive_local import human, make_local, online_only

    status.update(label="Checking which videos are on this computer…")
    cloud = [v for v in dict.fromkeys(videos) if online_only(v)]
    for i, v in enumerate(cloud, 1):
        label = f"Downloading from Google Drive ({i}/{len(cloud)}): {v.name}"
        status.update(label=label)
        dl = st.progress(0.0, text=f"{label}  ·  starting…")
        make_local(
            v, str(v.relative_to(CONTENT_ROOT)),
            on_progress=lambda done, total, dl=dl, label=label: dl.progress(
                min(done / total, 1.0) if total else 0.0,
                text=f"{label}  ·  {human(done)} / {human(total)}" if total else label),
        )
        dl.progress(1.0, text=f"Downloaded {v.name}")


@st.cache_data(ttl=60, show_spinner=False)
def cloud_download_size(drive_paths) -> str:
    """How much of these videos still has to come down from Google Drive ("" if none)."""
    from drive_local import human, online_only
    from point_video import video_on_disk

    if CONTENT_ROOT is None:
        return ""
    total = 0
    for p in set(drive_paths):
        v = video_on_disk(p, CONTENT_ROOT)
        if v is not None and v.exists() and online_only(v):
            total += v.stat().st_size
    return human(total) if total else ""


SENTENCES_PATH = REPO / "src" / "clean_and_chunk" / "output" / "sentences.parquet"


def sentences_df():
    return load_sentences(str(SENTENCES_PATH), SENTENCES_PATH.stat().st_mtime) if SENTENCES_PATH.exists() else None


# =============================================================== tab 3: questions & answers
QA_SENTENCES = REPO / "src" / "clean_and_chunk" / "output" / "sentences.parquet"
QA_CHUNKS = REPO / "src" / "clean_and_chunk" / "output" / "chunks.parquet"


@st.cache_resource(show_spinner="Reading every question asked in the interviews (first time ~15 s)…")
def qa_index(mtime: float):
    """Every question asked + its answer, and the questions' meaning vectors. Rebuilt when the data changes."""
    import qa_pairs

    pairs = qa_pairs.load_pairs(QA_SENTENCES, QA_CHUNKS)
    vecs = embedder().embed_query_batch(pairs["question"].tolist()) if len(pairs) else None
    return pairs, vecs


with qa_tab:
    import qa_pairs

    st.write("Ask a question and see **everyone's answer** to it: every interview where the same question "
             "(or one that means the same) was asked, even once. Answers come first; the question asked is underneath.")
    if not QA_SENTENCES.exists():
        st.warning("No transcript data yet: build it first: ./build-search-index.sh (see HOWTO.md).")
    else:
        with st.form("qa_form"):
            qa_query = st.text_input("Question", placeholder="What is your hope for the future?")
            f1, f2, f3, f4 = st.columns([1.2, 1, 1, 1])
            qa_min = f1.slider("How close the question must be", 0.50, 0.95, 0.75, 0.01,
                               help="Higher = only questions worded almost the same; lower = broader topic")
            qa_words = f2.number_input("Min. answer length (words)", 0, 200, 5, step=5,
                                       help="Hides questions that got no real answer")
            qa_one = f3.checkbox("One answer per video", value=True,
                                 help="If the question was asked twice in a video, keep the closer match")
            qa_k = f4.number_input("Max results", 5, 500, 100, step=5)
            qa_go = st.form_submit_button("💬 Find answers", type="primary")

        if qa_go and qa_query.strip():
            pairs, vecs = qa_index(QA_SENTENCES.stat().st_mtime)
            hits = qa_pairs.match(pairs, vecs, embedder().embed_query(qa_query.strip()), min_score=qa_min,
                                  min_answer_words=int(qa_words), one_per_video=qa_one).head(int(qa_k))
            # every place the question was asked (also ones with short answers / asked twice in a video)
            asked = qa_pairs.match(pairs, vecs, embedder().embed_query(qa_query.strip()), min_score=qa_min,
                                   min_answer_words=0, one_per_video=False).head(int(qa_k))
            st.session_state["qa_results"] = {"query": qa_query.strip(), "hits": hits, "asked": asked}

        res = st.session_state.get("qa_results")
        if res is not None:
            hits = res["hits"]
            if hits.empty:
                st.info("Nobody was asked that. Try lowering “How close the question must be”.")
            else:
                st.success(f"{len(hits)} answers to “{res['query']}” from {hits['speaker'].nunique()} people "
                           f"in {hits['source_file'].nunique()} videos")
                table = pd.DataFrame({
                    "Match": hits["score"],
                    "Speaker": hits["speaker"], "Role": hits["role"],
                    "Answer": hits["answer"],
                    "Question asked": hits["question"],
                    "Asked at": [hms(x) for x in hits["q_start"]],
                    "Answer at": [hms(x) for x in hits["a_start"]],
                    "Video": hits["title"], "Date": hits["date"], "Source": hits["source_file"],
                })
                st.download_button("⬇️ Download as CSV", table.to_csv(index=False).encode("utf-8"),
                                   "answers.csv", "text/csv")
                st.caption("Tick rows (left edge) and send them to the 🎬 Video builder tab as question + answer clips.")
                picked_tbl = st.dataframe(
                    table, hide_index=True, width="stretch",
                    on_select="rerun", selection_mode="multi-row", key="qa_table",
                    column_config={
                        "Match": st.column_config.NumberColumn(format="%.2f", width="small"),
                        "Answer": st.column_config.TextColumn(width="large"),
                        "Question asked": st.column_config.TextColumn(width="medium"),
                    },
                )
                qa_picked = picked_tbl.selection.rows if picked_tbl is not None else []

                c1, c2, c3 = st.columns([1, 1, 1.4])
                q_len = c1.number_input("Question clip (s)", 0.0, 30.0, 10.0, step=1.0,
                                        help="Up to this much of the question, ending where the answer starts")
                a_min, a_max = c2.slider("Answer length (s)", 3, 60, (10, 15),
                                         help="Each answer ends where a sentence ends, inside this range "
                                              "(shorter only if the person said less)")
                c3.caption("Each answer becomes one clip: the question, then the answer. "
                           "Set the question length to 0 for answers only. In the video, every cut is moved "
                           "to the nearest gap between words.")

                def send_answers(rows: pd.DataFrame) -> int:
                    have = {item["id"] for item in st.session_state["reel"]}
                    added = 0
                    for _, r in rows.iterrows():
                        key = "qa:" + r["qa_id"]
                        if key in have:
                            continue
                        start, end = qa_pairs.clip_times(r, q_len, a_min, a_max, include_question=q_len > 0)
                        st.session_state["reel"].append({
                            "id": key, "title": r["title"], "speaker": r["speaker"], "role": r["role"],
                            "text": f"Q: {r['question']}  A: {r['answer']}", "source_file": r["source_file"],
                            "start": start, "end": end,
                        })
                        added += 1
                    return added

                b1, b2, _ = st.columns([1.3, 1, 3])
                if b1.button(f"➕ Send {len(qa_picked)} selected to Video builder", disabled=not qa_picked,
                             key="qa_send_sel"):
                    st.success(f"Added {send_answers(hits.iloc[qa_picked])} answer(s). Open the 🎬 Video builder tab.")
                if b2.button(f"➕ Send all {len(hits)}", key="qa_send_all"):
                    st.success(f"Added {send_answers(hits)} answer(s). Open the 🎬 Video builder tab.")

            # ---- where the question was asked: pick one to put in the video (e.g. as the opening question)
            asked = res.get("asked")
            if asked is not None and not asked.empty:
                st.divider()
                st.subheader(f"Where the question was asked ({len(asked)})")
                st.caption("Every time this question (or one meaning the same) was asked. Tick one and add just the "
                           "question to the video, e.g. at the start, then add the answers above with "
                           "**Question clip (s) = 0** so the question isn't repeated before each answer.")
                asked_tbl = pd.DataFrame({
                    "Match": asked["score"],
                    "Question": asked["question"],
                    "Asked at": [hms(x) for x in asked["q_start"]],
                    "Length (s)": [round(e - s, 1) for s, e in
                                   (qa_pairs.question_clip_times(r) for _, r in asked.iterrows())],
                    "Asked to": asked["speaker"], "Video": asked["title"], "Source": asked["source_file"],
                })
                asked_pick = st.dataframe(
                    asked_tbl, hide_index=True, width="stretch",
                    on_select="rerun", selection_mode="multi-row", key="qa_asked_table",
                    column_config={
                        "Match": st.column_config.NumberColumn(format="%.2f", width="small"),
                        "Question": st.column_config.TextColumn(width="large"),
                    },
                )
                asked_rows = asked_pick.selection.rows if asked_pick is not None else []

                def add_questions(rows: pd.DataFrame, at_start: bool) -> int:
                    have = {item["id"] for item in st.session_state["reel"]}
                    new_items = []
                    for _, r in rows.iterrows():
                        key = "q:" + r["qa_id"]
                        if key in have:
                            continue
                        start, end = qa_pairs.question_clip_times(r)
                        new_items.append({
                            "id": key, "title": r["title"], "speaker": r["speaker"], "role": r["role"],
                            "text": f"Q: {r['question']}", "source_file": r["source_file"],
                            "start": start, "end": end,
                        })
                    reel = st.session_state["reel"]
                    if at_start:
                        reel[0:0] = new_items
                    else:
                        reel.extend(new_items)
                    return len(new_items)

                n_sel = len(asked_rows)
                q1, q2, _ = st.columns([1.3, 1.3, 2.4])
                if q1.button(f"⬆️ Add {n_sel} question(s) to the START of the video", disabled=not n_sel,
                             key="qa_q_start"):
                    st.success(f"Added {add_questions(asked.iloc[asked_rows], True)} question clip(s) at the start. "
                               "Open the 🎬 Video builder tab.")
                if q2.button(f"⬇️ Add {n_sel} question(s) to the END", disabled=not n_sel, key="qa_q_end"):
                    st.success(f"Added {add_questions(asked.iloc[asked_rows], False)} question clip(s) at the end. "
                               "Open the 🎬 Video builder tab.")


# =============================================================== tab 4: central points
with points_tab:
    import central_points as CP

    st.write("Group every interview answer by its **central point** (answer-driven), find the sentence that makes "
             "the point, and list a clip for each: up to 10 s of the question, then 10–15 s of the answer around "
             "that sentence. Review it, then download the **master CSV** (with Google Drive paths).")
    if not QA_SENTENCES.exists():
        st.warning("No transcript data yet: build it first: ./build-search-index.sh (see HOWTO.md).")
    else:
        st.session_state.setdefault(
            "cp_points", pd.DataFrame({"Central point": list(CP.DEFAULT_POINTS),
                                       "What it sounds like": list(CP.DEFAULT_POINTS.values())}))
        with st.expander(f"Central points ({len(st.session_state['cp_points'])}) — click to edit, add or remove"):
            st.caption("Write the description the way a speaker would say it: that matches best. "
                       "Add rows at the bottom; select a row and press Delete to remove it.")
            edited_points = st.data_editor(
                st.session_state["cp_points"], num_rows="dynamic", hide_index=True, width="stretch",
                key="cp_points_editor",
                column_config={"What it sounds like": st.column_config.TextColumn(width="large")},
            )
            if st.button("↩️ Reset to the default points", key="cp_reset"):
                st.session_state.pop("cp_points", None)
                st.session_state.pop("cp_points_editor", None)
                st.rerun()

        o1, o2, o3, o4 = st.columns([1, 1, 1, 1.2])
        cp_min = o1.slider("How clearly it must make the point", 0.60, 0.90, 0.70, 0.01, key="cp_min",
                           help="Higher = fewer, clearer answers. 0.70 keeps most real answers; below that it gets noisy")
        cp_q = o2.number_input("Question clip (s)", 0.0, 30.0, 10.0, step=1.0, key="cp_q")
        cp_a = o3.slider("Answer clip (s)", 3, 60, (10, 15), key="cp_a",
                         help="Around the central sentence, on sentence boundaries")
        cp_skip = o4.checkbox("Skip internal meetings and English lessons", value=True, key="cp_skip",
                              help="Board meeting and the English-lesson recordings aren't interviews")

        if st.button("🎯 Find central points", type="primary", key="cp_go"):
            pts = {str(r["Central point"]).strip(): str(r["What it sounds like"]).strip()
                   for _, r in edited_points.iterrows()
                   if str(r.get("Central point") or "").strip() and str(r.get("What it sounds like") or "").strip()}
            if not pts:
                st.error("Add at least one central point (name and description).")
            else:
                st.session_state["cp_points"] = edited_points

                def rel_video(source_file: str) -> str:
                    from montage import find_video_for_srt

                    if CONTENT_ROOT is None:
                        return ""
                    v = find_video_for_srt(CONTENT_ROOT / source_file)
                    return str(v.relative_to(CONTENT_ROOT)) if v else ""

                with st.status("Finding central points…", expanded=True) as status:
                    pairs, _ = qa_index(QA_SENTENCES.stat().st_mtime)
                    bar = st.progress(0.0, text="Reading answers (first time ~2 min, then saved)…")
                    df = CP.find_central_points(
                        pairs, embedder()._embed, pts, min_score=cp_min,
                        exclude_roles=CP.DEFAULT_EXCLUDE_ROLES if cp_skip else (),
                        question_s=cp_q, answer_min_s=cp_a[0], answer_max_s=cp_a[1], video_path=rel_video,
                        on_progress=lambda d, t: bar.progress(d / t, text=f"Reading answers: {d}/{t} sentences"),
                    )
                    bar.progress(1.0, text="Done")
                    status.update(label=f"{len(df)} answers matched to {df['central_point'].nunique() if len(df) else 0} "
                                        "central points", state="complete")
                st.session_state["cp_results"] = df
                for k in [k for k in st.session_state if str(k).startswith("cp_table")]:
                    del st.session_state[k]

        df = st.session_state.get("cp_results")
        if df is not None:
            if df.empty:
                st.info("No answers matched. Lower “How clearly it must make the point”.")
            else:
                st.subheader("Summary")
                summ = CP.summary(df)
                summ["answer_seconds"] = summ["answer_seconds"].map(lambda s: hms(s))
                st.dataframe(summ.rename(columns={"central_point": "Central point", "answers": "Answers",
                                                  "people": "People", "answer_seconds": "Answer time"}),
                             hide_index=True, width="stretch")

                st.subheader("Master CSV")
                show = st.multiselect("Show central points", list(dict.fromkeys(df["central_point"])),
                                      key="cp_show", placeholder="All")
                st.caption("Review here: untick **include** to drop a clip, edit **highlight** (the on-screen "
                           "“Name: point” line). Your edits go into the CSV download.")
                view = df if not show else df[df["central_point"].isin(show)]
                cols = ["central_point", "rank_in_point", "include", "score", "highlight", "speaker", "role",
                        "question", "question_start", "answer_clip_start", "answer_clip_end", "answer_clip_s",
                        "video_drive_path", "central_sentence", "also_about", "full_answer"]
                table = view.assign(include=view["include"].eq("yes"))[cols]
                edited = st.data_editor(
                    table, hide_index=True, width="stretch", key="cp_table_" + "|".join(show),
                    disabled=[c for c in cols if c not in ("include", "highlight")],
                    column_config={
                        "include": st.column_config.CheckboxColumn("include", width="small"),
                        "score": st.column_config.NumberColumn(format="%.2f", width="small"),
                        "highlight": st.column_config.TextColumn(width="medium"),
                        "full_answer": st.column_config.TextColumn(width="large"),
                    },
                )
                # put the edits back into the full result, so the download has every row
                full = df.copy()
                full.loc[edited.index, "include"] = edited["include"].map({True: "yes", False: "no"})
                full.loc[edited.index, "highlight"] = edited["highlight"]
                st.session_state["cp_results"] = full
                kept = int(full["include"].eq("yes").sum())
                st.download_button(f"⬇️ Download master CSV ({kept} included of {len(full)})",
                                   full.to_csv(index=False).encode("utf-8"), "central_points_master.csv",
                                   "text/csv", type="primary")
                if CONTENT_ERROR:
                    st.caption("Video paths are empty until the Drive folder is set in config.toml.")

                # ---- one folder per central point in the output folder
                st.subheader("Generate per central point")
                try:
                    from project_config import output_dir

                    out_root, out_error = output_dir(), None
                except ConfigError as exc:
                    out_root, out_error = None, str(exc)
                if out_error:
                    st.error(f"Can't save: {out_error}")
                else:
                    shown = str(out_root).split("Shared drives/", 1)[-1] if "Shared drives/" in str(out_root) \
                        else str(out_root)
                    st.caption(f"Saved to **{shown}/<central point>/** "
                               f"({'your Drive folder, mounted by Docker' if os.environ.get('OUTPUT_DIR') else 'output_dir in config.toml'}). "
                               "Only included rows are saved, best match first.")
                    v1, v2, v3 = st.columns([1, 1.2, 1.6])
                    cp_size = v1.selectbox("Video size", ["1280×720", "1920×1080"], key="cp_size")
                    cp_burn = v2.checkbox("Burn transcript into the video", value=True, key="cp_burn",
                                          help="Off: the transcript comes as a separate .srt (add it on YouTube / "
                                               "in an editor). On: also drawn on the video")
                    cp_question = v3.radio("Interviewer's question", ["once", "none", "each"], horizontal=True,
                                           key="cp_question",
                                           format_func={"once": "Once, at the start", "none": "None",
                                                        "each": "Before every answer"}.get)
                    for i, point in enumerate(dict.fromkeys(full["central_point"])):
                        rows = full[full["central_point"] == point]
                        n_in = int(rows["include"].eq("yes").sum())
                        secs = rows.loc[rows["include"].eq("yes"), "answer_clip_s"].sum()
                        with st.container(border=True):
                            c_name, c_csv, c_vid = st.columns([3, 1, 1])
                            need = cloud_download_size(rows.loc[rows["include"].eq("yes"), "video_drive_path"])
                            c_name.markdown(f"**{point}**  \n{n_in} clips · {rows['speaker'].nunique()} people · "
                                            f"{hms(secs)} of answers · "
                                            + (f"⬇️ needs {need} from Drive" if need else "✅ videos on this computer")
                                            + f"  \n`{CP.folder_name(point)}/`")
                            if c_csv.button("📄 Generate CSV", key=f"cp_csv_{i}", disabled=n_in == 0):
                                try:
                                    path = CP.save_point_csv(full, point, out_root)
                                    c_name.success(f"Saved {n_in} clips → `{CP.folder_name(point)}/{path.name}`")
                                except Exception as exc:  # noqa: BLE001
                                    c_name.error(f"Couldn't save: {exc}")
                            if c_vid.button("🎬 Generate video", key=f"cp_vid_{i}", disabled=n_in == 0 or CONTENT_ROOT is None,
                                            help="One video for this point (the answers, best first), each clip "
                                                 "also as its own file in clips/, plus transcript SRT, "
                                                 "“Name: point” SRT, MP3 and clips.csv"):
                                st.session_state["cp_make_video"] = point
                    point = st.session_state.pop("cp_make_video", None)
                    if point:
                        import point_video as PV

                        rows = PV.point_rows(full, point)
                        videos = [PV.video_on_disk(p, CONTENT_ROOT) for p in rows["video_drive_path"]]
                        missing = rows.loc[[v is None or not v.exists() for v in videos], "speaker"].tolist()
                        if missing:
                            st.warning(f"Skipping {len(missing)} clip(s) with no video next to the transcript: "
                                       + ", ".join(missing))
                        try:
                            with st.status(f"Making the video for “{point}”…", expanded=True) as status:
                                download_from_drive([v for v in videos if v is not None and v.exists()], status)
                                status.update(label=f"Cutting and joining clips for “{point}”…")
                                bar = st.progress(0.0)
                                sents = sentences_df()
                                result = PV.build_point_video(
                                    rows, point, out_root, CONTENT_ROOT,
                                    lambda src, s, e: captions_for(sents, src, s, e) if sents is not None else [],
                                    size=(1920, 1080) if cp_size.startswith("1920") else (1280, 720),
                                    burn_captions=cp_burn, snap_to_pauses=True, question=cp_question,
                                    on_progress=lambda d, n, name: bar.progress(d / n, text=f"{d}/{n}  {name}"),
                                )
                                status.update(label=f"Video ready: {point}", state="complete")
                            st.success(f"Saved to `{CP.folder_name(point)}/`: "
                                       + ", ".join(f"`{p.name}`" for p in result.values())
                                       + f" ({len(list(result['clips'].glob('*.mp4')))} clip files in `clips/`)")
                            st.video(str(result["video"]))
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"Couldn't make the video for “{point}”: {exc}")


# =============================================================== tab 5: video builder
def video_for(item: dict):
    from montage import find_video_for_srt

    if CONTENT_ROOT is None or not item.get("source_file"):
        return None
    return find_video_for_srt(CONTENT_ROOT / item["source_file"])


with builder_tab:
    from montage import Clip, build_montage

    reel = st.session_state["reel"]
    st.write("Arrange the moments sent from 🔎 Search or 💬 Questions & answers: move them ↑ ↓, trim start/end, remove ✕, "
             "then generate one video with the transcript as captions. Source videos are only read.")
    if CONTENT_ERROR:
        st.warning(f"Videos can't be found until the Drive folder is set. {CONTENT_ERROR}")
    if not reel:
        st.info("Nothing here yet. In 🔎 Search interviews or 💬 Questions & answers, tick rows and click **Send … to Video builder**.")
    else:
        total = 0.0
        for i, item in enumerate(list(reel)):
            key = item["id"]
            with st.container(border=True):
                c_num, c_info, c_start, c_end, c_up, c_down, c_del = st.columns([0.35, 4, 1.1, 1.1, 0.4, 0.4, 0.4])
                c_num.markdown(f"### {i + 1}")
                video = video_for(item)
                status = "" if video else "  \n⚠️ video not found next to the transcript"
                c_info.markdown(f"**{item['title']}** · {item['speaker']} ({item['role']})  \n"
                                f"{item['text'][:220]}{'…' if len(item['text']) > 220 else ''}{status}")
                item["start"] = c_start.number_input("Start (s)", min_value=0.0, value=float(item["start"]),
                                                     step=0.5, key=f"start_{key}")
                c_start.caption(hms(item["start"]))
                item["end"] = c_end.number_input("End (s)", min_value=0.0, value=float(item["end"]),
                                                 step=0.5, key=f"end_{key}")
                c_end.caption(f"{hms(item['end'])} · {max(0.0, item['end'] - item['start']):.0f}s")
                total += max(0.0, item["end"] - item["start"])
                if c_up.button("↑", key=f"up_{key}", disabled=i == 0, help="Move up"):
                    reel[i - 1], reel[i] = reel[i], reel[i - 1]
                    st.rerun()
                if c_down.button("↓", key=f"down_{key}", disabled=i == len(reel) - 1, help="Move down"):
                    reel[i + 1], reel[i] = reel[i], reel[i + 1]
                    st.rerun()
                if c_del.button("✕", key=f"del_{key}", help="Remove"):
                    reel.pop(i)
                    st.rerun()

        st.markdown(f"**{len(reel)} moment(s), {hms(total)} total**")
        o1, o2, o3, o4 = st.columns([1, 1, 1, 1])
        with_captions = o1.checkbox("Captions (transcript)", value=True)
        snap = o1.checkbox("Cut between words", value=True,
                           help="Transcript times are rounded to whole seconds; this moves each cut to the "
                                "nearest gap between words so clips don't start or end mid-word")
        words = o2.slider("Words per caption", 3, 6, 4, disabled=not with_captions,
                          help="3–5 reads best (HyperFrames caption guidance)")
        resolution = o3.selectbox("Size", ["1280×720", "1920×1080"])
        if o4.button("🗑️ Clear all"):
            reel.clear()
            st.session_state.pop("montage", None)
            st.rerun()

        if st.button("🎬 Generate video", type="primary"):
            problems = []
            for n, item in enumerate(reel, 1):
                if item["end"] - item["start"] <= 0.2:
                    problems.append(f"#{n} {item['title']}: End must be after Start")
                if video_for(item) is None:
                    problems.append(f"#{n} {item['title']}: no video found next to {item['source_file']}")
            if problems:
                for p in problems:
                    st.error(p)
            else:
                sent_path = REPO / "src" / "clean_and_chunk" / "output" / "sentences.parquet"
                sentences = load_sentences(str(sent_path), sent_path.stat().st_mtime) if sent_path.exists() else None
                clips = [
                    Clip(video=video_for(item), start=item["start"], end=item["end"],
                         captions=captions_for(sentences, item["source_file"], item["start"], item["end"])
                         if (with_captions and sentences is not None) else [],
                         label=f"{n}. {item['title']} {hms(item['start'])}–{hms(item['end'])}")
                    for n, item in enumerate(reel, 1)
                ]
                size = (1920, 1080) if resolution.startswith("1920") else (1280, 720)
                out = Path(tempfile.mkdtemp(prefix="video_builder_")) / "interview_moments.mp4"
                try:
                    with st.status("Generating video…", expanded=True) as status:
                        # videos still only in Google Drive's cloud: download them first, with progress
                        download_from_drive([c.video for c in clips], status)
                        status.update(label="Generating video…")
                        bar = st.progress(0.0)
                        build_montage(
                            clips, out, size=size, captions=with_captions, words_per_caption=words,
                            snap_to_pauses=snap,
                            on_progress=lambda done, n, name: bar.progress(done / n, text=f"{done}/{n}  {name}"),
                        )
                        status.update(label="Video ready", state="complete")
                    st.session_state["montage"] = str(out)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Couldn't make the video: {exc}")

    if st.session_state.get("montage") and Path(st.session_state["montage"]).exists():
        result = Path(st.session_state["montage"])
        st.subheader("Result")
        st.video(str(result))
        st.download_button("⬇️ Download video", result.read_bytes(), result.name, "video/mp4")
