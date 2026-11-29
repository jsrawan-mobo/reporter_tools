"""Questions asked in the interviews, each paired with the answer that follows it.

Built from clean_and_chunk's sentences.parquet (timed sentences) and chunks.parquet (speaker / role / video).
All times are seconds in the actual video file (source_start), so they can be cut directly.

    from qa_pairs import load_pairs, match
    pairs = load_pairs()                                     # one row per question asked
    hits = match(pairs, question_vecs, query_vec)            # most similar questions first

CLI (uses the nomic model from src/embeddings):
    poetry run python src/scripts/qa_pairs.py "What is your hope for the future?"
    poetry run python src/scripts/qa_pairs.py --list         # every question found
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parents[1] / "clean_and_chunk" / "output"
SENTENCES_FILE = OUTPUT / "sentences.parquet"
CHUNKS_FILE = OUTPUT / "chunks.parquet"

# Also counts "So what is your hope for Ukraine." (no "?") as a question when it's asked of someone.
_ASKED = re.compile(
    r"^(so |and |but |okay |ok |now |then |well )*"
    r"(what|how|why|where|when|who|which|do|did|does|are|were|is|was|can|could|would|will|have|has|tell me)\b"
    r".*\b(you|your|yours|yourself)\b",
    re.IGNORECASE,
)
# A question is too broken to use if it's this short or mostly repeated words.
MIN_QUESTION_WORDS = 3


def is_question(text: str, flagged: bool) -> bool:
    text = (text or "").strip()
    if len(text.split()) < MIN_QUESTION_WORDS:
        return False
    return bool(flagged) or bool(_ASKED.match(text))


def ends_answer(text: str, flagged: bool) -> bool:
    """Does this question start a new question-and-answer, i.e. is it asked TO the speaker?

    Questions addressed to "you" do; a speaker's own short rhetorical question
    ("What does it mean?") is part of their answer.
    """
    text = (text or "").strip()
    return bool(_ASKED.match(text)) or (bool(flagged) and len(text.split()) >= 6)


def build_pairs(sentences: pd.DataFrame, chunks: pd.DataFrame | None = None,
                max_answer_s: float = 90.0, merge_gap_s: float = 4.0) -> pd.DataFrame:
    """One row per question asked (back-to-back questions are merged), with the answer after it.

    The answer runs until the next question or max_answer_s, whichever comes first.
    Columns: qa_id, video_id, source_file, question, q_start, q_end, answer, a_start, a_end,
             answer_words, a_sent_starts, a_sent_ends, a_sent_texts, speaker, role, title, collection, date.
    """
    s = sentences.sort_values(["video_id", "sent_idx"]).copy()
    s["v_start"] = s["source_start"].astype(float)
    s["v_end"] = s["v_start"] + (s["end"] - s["start"]).astype(float)
    s["asked"] = [is_question(t, f) for t, f in zip(s["text"], s["is_question"])]
    s["new_q"] = [a and ends_answer(t, f) for a, t, f in zip(s["asked"], s["text"], s["is_question"])]
    filler = s["is_filler"] if "is_filler" in s else pd.Series(False, index=s.index)
    s["filler"] = filler.fillna(False).astype(bool)

    rows = []
    for source_file, g in s.groupby("source_file", sort=False):
        g = g.reset_index(drop=True)
        i, n = 0, len(g)
        while i < n:
            if not g.at[i, "asked"]:
                i += 1
                continue
            # the question: this sentence plus any questions right after it
            j = i
            while j + 1 < n and g.at[j + 1, "asked"] and g.at[j + 1, "v_start"] - g.at[j, "v_end"] <= merge_gap_s:
                j += 1
            q = g.iloc[i:j + 1]
            # the answer: sentences until the next question (or the time limit)
            k = j + 1
            a_idx = []
            while k < n and not g.at[k, "new_q"] and g.at[k, "v_start"] - g.at[j, "v_end"] <= max_answer_s:
                if not g.at[k, "filler"]:
                    a_idx.append(k)
                k += 1
            a = g.iloc[a_idx]
            rows.append({
                "qa_id": f"{source_file}@{q['v_start'].iloc[0]:.1f}",
                "video_id": g.at[i, "video_id"],
                "source_file": source_file,
                "question": " ".join(q["text"]),
                "q_start": float(q["v_start"].iloc[0]),
                "q_end": float(q["v_end"].iloc[-1]),
                "answer": " ".join(a["text"]),
                "a_start": float(a["v_start"].iloc[0]) if len(a) else float(q["v_end"].iloc[-1]),
                "a_end": float(a["v_end"].iloc[-1]) if len(a) else float(q["v_end"].iloc[-1]),
                "answer_words": int(a["text"].str.split().str.len().sum()) if len(a) else 0,
                "a_sent_starts": [float(x) for x in a["v_start"]],  # each answer sentence: start,
                "a_sent_ends": [float(x) for x in a["v_end"]],      # end (video seconds)
                "a_sent_texts": [str(x) for x in a["text"]],        # and text
            })
            # the next pair starts after this answer (a speaker's own question inside it doesn't start one)
            i = k if a_idx else j + 1

    pairs = pd.DataFrame(rows)
    if pairs.empty:
        return pairs
    if chunks is not None and len(chunks):
        meta_cols = [c for c in ["speaker", "role", "title", "collection", "date"] if c in chunks]
        meta = chunks.drop_duplicates("source_file")[["source_file", *meta_cols]]
        pairs = pairs.merge(meta, on="source_file", how="left")
    for col in ["speaker", "role", "title", "collection", "date"]:
        if col not in pairs:
            pairs[col] = ""
    # no speaker on record: fall back to the video's folder name
    folder = pairs["source_file"].str.split("/").str[-2].fillna("")
    pairs["speaker"] = pairs["speaker"].where(pairs["speaker"].notna() & (pairs["speaker"] != ""), "?")
    pairs["title"] = pairs["title"].where(pairs["title"].notna() & (pairs["title"] != ""), folder)
    pairs[["role", "collection", "date"]] = pairs[["role", "collection", "date"]].fillna("").astype(str)
    return pairs


def load_pairs(sentences_file: Path = SENTENCES_FILE, chunks_file: Path = CHUNKS_FILE, **kw) -> pd.DataFrame:
    sentences = pd.read_parquet(sentences_file)
    chunks = pd.read_parquet(chunks_file) if Path(chunks_file).exists() else None
    return build_pairs(sentences, chunks, **kw)


def match(pairs: pd.DataFrame, question_vecs: np.ndarray, query_vec: np.ndarray,
          min_score: float = 0.0, min_answer_words: int = 0, one_per_video: bool = True) -> pd.DataFrame:
    """Pairs whose question means the same as the query, best first. Vectors must be unit length."""
    with np.errstate(all="ignore"):  # macOS Accelerate raises spurious matmul warnings
        scores = np.asarray(question_vecs, dtype=np.float32) @ np.asarray(query_vec, dtype=np.float32)
    out = pairs.assign(score=scores)
    out = out[(out["score"] >= min_score) & (out["answer_words"] >= min_answer_words)]
    out = out.sort_values("score", ascending=False)
    if one_per_video:
        out = out.drop_duplicates("source_file")
    return out.reset_index(drop=True)


def clip_times(pair, question_s: float = 10.0, answer_min_s: float = 10.0, answer_max_s: float = 15.0,
               include_question: bool = True) -> tuple[float, float]:
    """(start, end) of one clip: up to question_s of the question, then the answer.

    The answer part lasts answer_min_s..answer_max_s and ends where a sentence ends (the last one that
    fits); shorter if the answer itself is shorter; cut at answer_max_s if one sentence runs past it.
    The question part ends where the answer starts, so nothing plays twice.
    """
    a_start = float(pair["a_start"])
    start = max(float(pair["q_start"]), a_start - question_s) if include_question else a_start
    ends = sorted(float(e) for e in (pair.get("a_sent_ends") if hasattr(pair, "get") else pair["a_sent_ends"])
                  if e is not None) if len(pair["a_sent_ends"]) else []
    lo, hi = a_start + answer_min_s, a_start + answer_max_s
    fitting = [e for e in ends if lo <= e <= hi]
    if fitting:
        end = fitting[-1]                       # last sentence that ends inside 10-15 s
    elif ends and ends[-1] < lo:
        end = ends[-1]                          # the whole answer is shorter than 10 s
    else:
        earlier = [e for e in ends if e < lo]
        # one long sentence runs past 15 s: stop at the sentence before if it's long enough, else at 15 s
        end = earlier[-1] if earlier and earlier[-1] - a_start >= answer_min_s * 0.7 else hi
    return round(start, 2), round(max(end, a_start + 1.0), 2)


def question_clip_times(pair, pad_s: float = 0.4, max_s: float = 15.0) -> tuple[float, float]:
    """(start, end) of just the question being asked, with a little room either side.

    Never runs into the answer; long questions are cut at max_s.
    """
    q_start, q_end, a_start = float(pair["q_start"]), float(pair["q_end"]), float(pair["a_start"])
    start = max(0.0, q_start - pad_s)
    end = min(q_end + pad_s, a_start) if a_start > q_end else q_end + pad_s
    return round(start, 2), round(min(end, start + max_s), 2)


def main() -> None:
    import argparse
    import sys

    p = argparse.ArgumentParser(description="Find everyone's answer to a question.")
    p.add_argument("question", nargs="?")
    p.add_argument("--list", action="store_true", help="print every question found")
    p.add_argument("-k", type=int, default=20)
    p.add_argument("--min-score", type=float, default=0.75)
    args = p.parse_args()

    pairs = load_pairs()
    if args.list or not args.question:
        for r in pairs.itertuples():
            print(f"{r.speaker or '?':12} {r.q_start:7.1f}s  {r.question}")
        print(f"\n{len(pairs)} questions in {pairs['source_file'].nunique()} videos")
        return

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "embeddings"))
    from embedder import Embedder

    emb = Embedder()
    vecs = emb.embed_query_batch(pairs["question"].tolist())
    hits = match(pairs, vecs, emb.embed_query(args.question), min_score=args.min_score).head(args.k)
    for r in hits.itertuples():
        print(f"\n[{r.score:.2f}] {r.speaker} ({r.role}) · {r.source_file} @ {r.q_start:.0f}s")
        print(f"  Q: {r.question}\n  A: {r.answer[:300]}")


if __name__ == "__main__":
    main()
