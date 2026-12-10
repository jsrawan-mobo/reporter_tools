"""Reporter tools dashboard.

  Tab 1  Transcribe & translate: a video -> whisper (-> English) -> subtitles, downloaded or saved to a folder;
         "Convert to embeddings" cleans + chunks them and adds them to search
  Tab 2  Search:        a question -> Qdrant -> every matching moment, with timestamps
  Tab 3  Q & A:         a question -> everyone who was asked it -> their answers (question + answer clips)
  Tab 4  Video builder: moments sent from tabs 2 and 3 -> reorder / trim / delete -> one video with captions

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

from project_config import ConfigError, content_dir, output_dir  # noqa: E402

# Relative video paths are looked up in your input folder (content_dir in config.toml).
try:
    CONTENT_ROOT, CONTENT_ERROR = content_dir(), None
except ConfigError as exc:
    CONTENT_ROOT, CONTENT_ERROR = None, str(exc)
try:
    OUTPUT_ROOT, OUTPUT_ERROR = output_dir(), None
except ConfigError as exc:
    OUTPUT_ROOT, OUTPUT_ERROR = None, str(exc)

# In Docker the folders are mounted at /content and /outputs; show people the paths on their own computer.
HOST_INPUT = os.environ.get("HOST_CONTENT_DIR", "")
HOST_OUTPUT = os.environ.get("HOST_OUTPUT_DIR", "")


def shown_path(path, root, host: str) -> str:
    """A path inside the app as the person sees it on their computer."""
    if path is None:
        return ""
    if host and root is not None:
        try:
            return str(Path(host) / Path(path).relative_to(root))
        except ValueError:
            pass
    return str(path)

LANGUAGES = {"English": "en", "Auto-detect": "auto", "Russian": "ru", "Ukrainian": "uk", "Romanian": "ro"}

st.set_page_config(page_title="Reporter Tools", page_icon="🎬", layout="wide")
st.title("Reporter Tools")
with st.sidebar:
    st.subheader("Folders")
    if CONTENT_ERROR:
        st.error(f"Input: not set. {CONTENT_ERROR}")
    else:
        st.markdown(f"**Input** (only read)  \n`{shown_path(CONTENT_ROOT, CONTENT_ROOT, HOST_INPUT)}`")
    if OUTPUT_ERROR:
        st.error(f"Output: {OUTPUT_ERROR}")
    else:
        st.markdown(f"**Output**  \n`{shown_path(OUTPUT_ROOT, OUTPUT_ROOT, HOST_OUTPUT)}`")
    st.caption("To change them, edit `config.toml` and run `./docker-up.sh` again.")
transcribe_tab, search_tab, qa_tab, builder_tab = st.tabs(
    ["🎙️ Transcribe & translate", "🔎 Search interviews", "💬 Questions & answers", "🎬 Video builder"]
)
st.session_state.setdefault("reel", [])  # moments sent from tab 2 to tab 3, in order


def hms(seconds) -> str:
    seconds = int(round(float(seconds or 0)))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h:02}:{m:02}:{s:02}" if h else f"{m:02}:{s:02}"


# =============================================================== tab 2: search
@st.cache_resource(show_spinner="Opening Qdrant…")
def qdrant_client():
    from qdrant_store import get_client

    return get_client()


@st.cache_resource(show_spinner="Loading the embedding model…")
def embedder():
    from embedder import Embedder

    return Embedder()


@st.cache_resource(show_spinner="Loading the reranker (first time: downloads ~0.12 GB)…")
def reranker():
    from reranker import Reranker

    return Reranker()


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
            s1, s2, s3 = st.columns([2, 1, 1.3])
            min_score = s1.slider("Minimum similarity", 0.30, 0.90, 0.55, 0.01,
                                  help="Lower = more moments, looser matches. Check the Score column and adjust.")
            limit = s2.number_input("Max results", 10, 2000, 200, step=10)
            use_rerank = s3.checkbox(f"Rerank the top {EC.RERANK_TOP}", value=True, key="search_rerank",
                                     help="A small local model reads your question with each of the top results "
                                          "and reorders them by how well they answer it (a few seconds). Tested "
                                          "better than similarity alone.")
            interviews_only = s3.checkbox("Interviews only", value=True, key="search_interviews",
                                          help="Leave out English lessons, meetings and partner updates")
            submitted = st.form_submit_button("Search", type="primary")

        if submitted and question.strip():
            conditions = [
                models.FieldCondition(key=key, match=models.MatchAny(any=chosen))
                for key, chosen in (("collection", collections), ("role", roles), ("speaker", speakers),
                                    ("content_type", ["interview"] if interviews_only else []))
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
            rr_scores = [None] * len(hits)
            if use_rerank and hits:
                from reranker import rerank

                with st.spinner(f"Reranking the top {min(len(hits), EC.RERANK_TOP)}…"):
                    hits, rr_scores = rerank(reranker(), question, hits, text=lambda h: h.payload.get("text", ""))
            rows = []
            for h, rr in zip(hits, rr_scores):
                p = h.payload
                # Times in the actual video file: source_start is where the chunk begins in the source
                # (start/end are on the cleaned document's timeline and can be offset from the video).
                video_start = float(p.get("source_start") if p.get("source_start") is not None else p.get("start") or 0)
                video_end = video_start + float(p.get("end") or 0) - float(p.get("start") or 0)
                rows.append({
                    "Rank": len(rows) + 1,
                    "Rerank": round(rr, 2) if rr is not None else None,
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
                        "Score": st.column_config.NumberColumn("Similarity", format="%.3f"),
                        "Rerank": st.column_config.NumberColumn(
                            format="%.2f", help="Reranker score: higher = answers the question better. "
                                                "Empty = below the reranked top results (similarity order)."),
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
        st.warning("No transcript data yet: build it first: ./build-search-index.sh (see SCRIPTS.md).")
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


# =============================================================== tab 1: transcribe & translate
# (last in the file because "Convert to embeddings" uses the search index and model opened above)
def output_folder_from(text: str) -> Path:
    """The folder typed by the person -> a folder the app can write. Raises ValueError with what to do."""
    import add_videos as AV

    p = Path(AV.clean_typed_path(text)).expanduser()
    if not str(text).strip():
        raise ValueError("Enter an output folder.")
    if HOST_OUTPUT and OUTPUT_ROOT is not None:        # Docker: only the mounted output folder is writable
        try:
            p = OUTPUT_ROOT / p.relative_to(HOST_OUTPUT)
        except ValueError:
            if not (OUTPUT_ROOT == p or OUTPUT_ROOT in p.parents):
                raise ValueError(f"The app runs in Docker, so it can only save inside your output folder:\n"
                                 f"{HOST_OUTPUT}\nPick a folder inside it (it is created if needed), or change "
                                 "output_dir in config.toml and run ./docker-up.sh again.")
    for root, host in ((CONTENT_ROOT, HOST_INPUT),):
        for base in (root, Path(host) if host else None):
            if base is not None and (p == base or base in p.parents):
                raise ValueError("That folder is inside the input folder, which is never written to. "
                                 "Pick a folder outside it.")
    if not p.is_absolute():
        raise ValueError("Use a full path, e.g. /Users/you/Documents/subtitles")
    if not p.exists():
        anchor = OUTPUT_ROOT if (OUTPUT_ROOT is not None and OUTPUT_ROOT in p.parents) else p.parent
        if not anchor.exists():
            raise ValueError(f"The folder above it doesn't exist: {shown_path(p.parent, OUTPUT_ROOT, HOST_OUTPUT)}")
        p.mkdir(parents=True, exist_ok=True)
    return p


with transcribe_tab:
    import add_videos as AV
    import transcribe_video as tv

    st.write("Turn a video into subtitles, translated to English if you like. Save them to a folder, then "
             "**Convert to embeddings** to make the video searchable. The video itself is only read.")
    video_input = st.text_input(
        "Video", key="tr_video",
        placeholder="Folder/Interview.mp4  (inside the input folder)  or a full path",
        help="A path inside your input folder or the full path. On a Mac, right-click the file, hold ⌥ Option, "
             "then Copy … as Pathname.")
    if st.button("Check video", key="tr_check"):
        st.session_state.pop("tr_result", None)
        try:
            st.session_state["tr_info"] = AV.check_video(video_input, CONTENT_ROOT,
                                                         OUTPUT_ROOT or (REPO / "outputs"), HOST_INPUT)
        except Exception as exc:  # noqa: BLE001
            st.session_state.pop("tr_info", None)
            st.error(str(exc))
    info = st.session_state.get("tr_info")
    if info is not None and AV.clean_typed_path(video_input) != info.shown:
        info = None                                     # the path was changed: check again

    if info is not None:
        length = hms(info.seconds) if info.seconds else ("unknown until downloaded" if info.in_cloud else "unknown")
        where = f"`{info.rel}` in the input folder" if info.rel else f"`{info.shown}` (outside the input folder)"
        st.success(f"Found {where} · {info.size / 1e6:,.0f} MB · {length}"
                   + (" · in Google Drive's cloud: it downloads first" if info.in_cloud else ""))
        if info.existing:
            st.info("Subtitles already exist for this video: " + ", ".join(f"`{x}`" for x in info.existing))

        models = tv.available_models()
        c1, c2, c3 = st.columns([2, 2, 1])
        model = c1.selectbox("Whisper model", models, key="tr_model",
                             index=models.index(tv.DEFAULT_MODEL) if tv.DEFAULT_MODEL in models else 0)
        language = c2.selectbox("Spoken language", list(LANGUAGES), key="tr_lang",
                                index=list(LANGUAGES).index("Auto-detect"))
        max_words = c3.number_input("Words per line", 3, 15, 7, key="tr_words", help="For the short-line SRT")
        t1, t2 = st.columns(2)
        translate = t1.checkbox("Translate to English", value=True, key="tr_translate",
                                help="Search and captions work in English. Whisper translates other languages.")
        keep_original = t2.checkbox("Also keep the original-language subtitles", value=True, key="tr_keep",
                                    disabled=not translate,
                                    help="Whisper runs twice (once to transcribe, once to translate), unless the "
                                         "speech is already English")

        save_mode = st.radio("Output", ["Save to a folder", "Download only"], horizontal=True, key="tr_save",
                             index=0 if OUTPUT_ROOT is not None else 1)
        out_folder, out_error = None, None
        if save_mode == "Save to a folder":
            default = shown_path(info.out_folder, OUTPUT_ROOT, HOST_OUTPUT)
            out_text = st.text_input("Output folder", value=default, key=f"tr_out_{info.shown}",
                                     help="Where the subtitles are saved. The default keeps the video's folder "
                                          "path, inside the output folder.")
            try:
                out_folder = output_folder_from(out_text)
            except ValueError as exc:
                out_error = str(exc)
                st.error(out_error)

        passes = 1 if not translate else (2 if keep_original else 1)
        st.caption(f"Whisper runs {'once' if passes == 1 else 'up to twice'}; on a laptop each pass can take about "
                   "as long as the video, or longer.")
        if st.button("Transcribe", type="primary", key="tr_go", disabled=not models or bool(out_error)):
            work = None
            try:
                with st.status("Transcribing…", expanded=True) as status:
                    if out_folder is None:
                        work = Path(tempfile.mkdtemp(prefix="transcribe_"))
                    bar = st.progress(0, text="Starting…")
                    log_box = st.empty()
                    lines: list[str] = []

                    def on_log(line: str):
                        lines.append(line)
                        log_box.code("\n".join(lines[-8:]), language=None)

                    saved = AV.transcribe_and_save(
                        info, out_folder or work, model=model, language=LANGUAGES[language], translate=translate,
                        keep_original=keep_original, max_words=int(max_words), on_log=on_log,
                        on_progress=lambda label, p: bar.progress(min(p, 100), text=f"{label}: {p}%"))
                    status.update(label="Done", state="complete")
                st.session_state["tr_result"] = {
                    "saved": saved, "kept": out_folder is not None, "shown": info.shown,
                    "files": {k: (Path(v).name, Path(v).read_bytes()) for k, v in saved.items()
                              if k in ("srt", "optimized", "original") and v},
                }
            except Exception as exc:  # noqa: BLE001 - show any failure in the page
                st.error(f"Transcription failed: {exc}")

    res = st.session_state.get("tr_result")
    if res and info is not None and res["shown"] == info.shown:
        saved = res["saved"]
        st.subheader(info.path.stem)
        lang = saved.get("language") or "?"
        st.caption(f"Spoken language: {lang} · subtitles in {'English' if saved['english'] else lang}")
        if res["kept"]:
            st.success("Saved in " + f"`{shown_path(saved['folder'], OUTPUT_ROOT, HOST_OUTPUT)}`: "
                       + ", ".join(f"`{name}`" for name, _ in res["files"].values()))
        cols = st.columns(len(res["files"]))
        labels = {"srt": "⬇️ Subtitles (SRT)", "optimized": "⬇️ Short-line SRT", "original": "⬇️ Original language"}
        for col, (key, (name, data)) in zip(cols, res["files"].items()):
            col.download_button(labels[key], data, name, "application/x-subrip", key=f"tr_dl_{key}")
        st.text_area("Preview", res["files"]["srt"][1].decode("utf-8", errors="replace"), height=220)

        st.markdown("**Make it searchable**")
        if not saved["english"]:
            st.warning("These subtitles aren't in English. Search works best on English: tick "
                       "“Translate to English” and transcribe again first.")
        reason = ("the output folder isn't set" if OUTPUT_ROOT is None else
                  "only videos inside the input folder can be added (clips are cut from there)" if not info.searchable
                  else "")
        if reason:
            st.caption(f"Convert to embeddings isn't available: {reason}.")
        if st.button("🧠 Convert to embeddings", key="tr_embed", disabled=bool(reason),
                     help="Runs the cleaning (duplicates, whisper loops, filler), splits into sentences and "
                          "chunks, and embeds only new or changed chunks into the search index"):
            try:
                with st.status("Adding to search…", expanded=True) as status:
                    copy = AV.search_copy(info, saved["optimized"], OUTPUT_ROOT)
                    st.write(f"Search copy: `{shown_path(copy, OUTPUT_ROOT, HOST_OUTPUT)}`")
                    summary = AV.update_search(OUTPUT_ROOT, client=qdrant_client(), embedder=embedder(),
                                               log=st.write)
                    status.update(label="Added to search", state="complete")
                st.cache_data.clear()            # filters, Q&A and captions read the new data
                st.success(f"Done: {summary['embedded']} new or changed chunk(s) embedded, "
                           f"{summary['total']} moments now searchable. Try it in 🔎 Search interviews.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Couldn't add it to search: {exc}")

    with st.expander("Add everything saved in the output folder to search"):
        added = AV.added_transcripts(OUTPUT_ROOT) if OUTPUT_ROOT is not None else {}
        st.write(f"{len(added)} transcript(s) saved for search in "
                 f"`{shown_path(OUTPUT_ROOT / AV.TRANSCRIPTS, OUTPUT_ROOT, HOST_OUTPUT) if OUTPUT_ROOT else '—'}`.")
        if st.button("🧠 Convert all to embeddings", key="tr_embed_all", disabled=not added):
            try:
                with st.status("Adding to search…", expanded=True) as status:
                    summary = AV.update_search(OUTPUT_ROOT, client=qdrant_client(), embedder=embedder(), log=st.write)
                    status.update(label="Added to search", state="complete")
                st.cache_data.clear()
                st.success(f"{summary['embedded']} chunk(s) embedded, {summary['total']} moments searchable.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Couldn't add them to search: {exc}")

