"""Group interview answers by their central point, and list the clip for each one (the "master CSV").

Answer-driven: every answer is matched to the central point it talks about, sentence by sentence,
so the clip is cut around the sentence that makes the point (not just the start of the answer).

    from central_points import DEFAULT_POINTS, find_central_points
    df = find_central_points(pairs, embed, DEFAULT_POINTS)     # one row per answer
    df.to_csv("central_points.csv", index=False)

CLI:
    poetry run python src/scripts/central_points.py                   # -> central_points.csv
    poetry run python src/scripts/central_points.py -o my.csv --min-score 0.75
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parents[1] / "clean_and_chunk" / "output"
VECTOR_CACHE = OUTPUT / "central_point_vectors.npz"   # sentence vectors, reused between runs
DRIVE_PREFIX = "HFundsMarketing/content"              # how paths are written in the CSV

# name -> what someone making this point sounds like (written as a speaker would say it: matches best)
DEFAULT_POINTS: dict[str, str] = {
    "Life before the war":
        "Before the war we had a good life in Ukraine: our home, my work, my family close to me, we were happy.",
    "Life in Moldova now: challenges":
        "Life in Moldova is hard: finding work, rent and money, prices, language, documents, starting over.",
    "Gratitude & message to supporters":
        "Thank you to everyone who supports us, to Moldova and to the donors; my message to people who help.",
    "Hope & dreams for the future":
        "My hope is peace and victory for Ukraine, the end of the war so we can go home; my dreams and plans for my life.",
    "Learning: English & new skills":
        "I am learning English and new skills, studying, finding a profession and a job in a new country.",
    "Trauma & mental health":
        "Stress, panic attacks, PTSD, anxiety; I needed a psychologist; the trauma stays with you.",
    "When the war started & escaping":
        "When the war started we woke up to explosions, air raid sirens, missiles and drones; we hid in basements, "
        "we were terrified, then we fled with the children and crossed the border to Moldova.",
    "Irina's school / center: needs & plans":
        "Our center and school for refugee children: we need funding, teachers, heating, a generator; our plans to open.",
    "Someone helped us":
        "A person or organization helped us: volunteers, the warehouse, Moldova for Peace and HFunds gave us food, "
        "diapers, support; thanks to them we survived.",
    "Community: volunteering & the arts":
        "I started volunteering to help other refugees; music, art, concerts and gatherings give our community strength.",
    "Children: school & wellbeing":
        "My children go to school here, they learn online, they miss home; the kids, their education and how they cope.",
    "What we lost / leaving home":
        "They took everything from me; I left my home, my husband and parents stayed behind, I was left alone with my children.",
}

# not interviews: internal meetings and English-lesson recordings
DEFAULT_EXCLUDE_ROLES = ("Board", "English teacher")
PREFIX = "clustering: "      # nomic task prefix used for both points and sentences

Embed = Callable[[list[str]], np.ndarray]   # texts -> unit vectors (one row per text)


def _key(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def embed_cached(texts: list[str], embed: Embed, cache: Path | None = VECTOR_CACHE,
                 on_progress: Callable[[int, int], None] | None = None, batch: int = 64) -> np.ndarray:
    """Vectors for texts, reusing ones computed before (saved in `cache`)."""
    store: dict[str, np.ndarray] = {}
    if cache and Path(cache).exists():
        with np.load(cache) as z:
            store = dict(zip(z["keys"].tolist(), z["vecs"]))
    keys = [_key(t) for t in texts]
    todo = [i for i, k in enumerate(keys) if k not in store]
    for n in range(0, len(todo), batch):
        part = todo[n:n + batch]
        for i, v in zip(part, embed([texts[i] for i in part])):
            store[keys[i]] = v
        if on_progress:
            on_progress(min(n + batch, len(todo)), len(todo))
    if todo and cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(cache).with_suffix(".tmp.npz")
        np.savez(tmp, keys=np.array(list(store)), vecs=np.array(list(store.values()), dtype=np.float32))
        tmp.replace(cache)
    return np.array([store[k] for k in keys], dtype=np.float32)


def short_point(text: str, max_words: int = 12) -> str:
    """The central sentence, shortened for an on-screen "Name: point" line."""
    words = text.strip().rstrip(".").split()
    return " ".join(words[:max_words]) + ("…" if len(words) > max_words else "")


def answer_window(starts: list[float], ends: list[float], center: int,
                  min_s: float = 10.0, max_s: float = 15.0) -> tuple[float, float]:
    """(start, end) of min_s..max_s around answer sentence `center`, on sentence boundaries.

    Grows sentence by sentence (after first, then before) until at least min_s, never past max_s
    unless the central sentence alone is longer (then it's cut at max_s).
    """
    i = j = center
    while ends[j] - starts[i] < min_s:
        grew = False
        if j + 1 < len(ends) and ends[j + 1] - starts[i] <= max_s:
            j, grew = j + 1, True
        elif i > 0 and ends[j] - starts[i - 1] <= max_s:
            i, grew = i - 1, True
        if not grew:
            break
    start, end = starts[i], ends[j]
    return round(start, 2), round(min(end, start + max_s), 2)


_TO_YOU = re.compile(r"\b(you|your|yours|yourself)\b", re.IGNORECASE)


def is_statement(text: str) -> bool:
    """A sentence the speaker states (not a question, not a line addressed to "you"), long enough to stand alone."""
    text = (text or "").strip()
    return "?" not in text and not _TO_YOU.search(text) and len(text.split()) >= 4


_FILLER = set("""okay ok yes yeah no so like um uh well know just really very i i'm it it's that this
the a an and but or then there here is was are be to of in on for with what thank thanks right good""".split())


def content_words(text: str) -> int:
    """Words that carry meaning (not okay / yeah / so / the ...): picks the stronger of two sentences."""
    return sum(1 for w in re.findall(r"[a-zA-Z']+", text.lower()) if w not in _FILLER)


def drive_path(rel: str) -> str:
    return f"{DRIVE_PREFIX}/{rel}" if rel else ""


def hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def find_central_points(
    pairs: pd.DataFrame,
    embed: Embed,
    points: dict[str, str] | None = None,
    min_score: float = 0.70,
    min_answer_words: int = 15,
    exclude_roles=DEFAULT_EXCLUDE_ROLES,
    question_s: float = 10.0,
    answer_min_s: float = 10.0,
    answer_max_s: float = 15.0,
    video_path: Callable[[str], str] | None = None,
    cache: Path | None = VECTOR_CACHE,
    on_progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """One row per answer that makes one of the points clearly enough, best matches first within each point.

    pairs: from qa_pairs.load_pairs(). embed: texts -> unit vectors (e.g. Embedder()._embed).
    video_path: source_file (transcript path) -> the video's path inside the Drive content folder.
    """
    points = points or DEFAULT_POINTS
    names = list(points)
    p = pairs[(pairs["answer_words"] >= min_answer_words) & ~pairs["role"].isin(exclude_roles)]
    p = p[p["a_sent_texts"].map(len) > 0].reset_index(drop=True)

    # the speaker's own sentences, two at a time (one short sentence alone matches poorly);
    # interviewer lines inside an answer are skipped so they can't make an answer look on-topic
    owner, idx, nxt, windows = [], [], [], []
    for a, texts in enumerate(p["a_sent_texts"]):
        own = [i for i, t in enumerate(texts) if is_statement(t)]
        for n_, i in enumerate(own):
            j = own[n_ + 1] if n_ + 1 < len(own) and own[n_ + 1] - i <= 2 else i
            owner.append(a)
            idx.append(i)
            nxt.append(j)
            windows.append(PREFIX + (texts[i] if j == i else f"{texts[i]} {texts[j]}"))
    if not windows:
        return pd.DataFrame()
    W = embed_cached(windows, embed, cache, on_progress)
    P = embed_cached([PREFIX + d for d in points.values()], embed, None)
    with np.errstate(all="ignore"):
        S = W @ P.T                                   # sentence x point
    owner, idx, nxt = np.array(owner), np.array(idx), np.array(nxt)

    rows = []
    for a in range(len(p)):
        mask = owner == a
        if not mask.any():                            # nothing the speaker states themselves
            continue
        scores = S[mask]                              # this answer's sentences x points
        best_per_point = scores.max(axis=0)
        order = np.argsort(-best_per_point)
        k = order[0]
        if best_per_point[k] < min_score:
            continue
        r = p.iloc[a]
        texts, starts, ends = r["a_sent_texts"], r["a_sent_starts"], r["a_sent_ends"]
        # the central sentence: of the best-matching pair of sentences, the one that says more
        best = int(scores[:, k].argmax())
        i, j = int(idx[mask][best]), int(nxt[mask][best])
        center = max((i, j), key=lambda x: content_words(texts[x]))
        a_start, a_end = answer_window(starts, ends, center, answer_min_s, answer_max_s)
        q_start = max(float(r["q_start"]), float(r["a_start"]) - question_s)
        q_end = float(r["a_start"])
        rel_video = video_path(r["source_file"]) if video_path else ""
        speaker = r["speaker"] if r["speaker"] not in ("", "?") else r["title"]
        rows.append({
            "central_point": names[k],
            "score": round(float(best_per_point[k]), 3),
            "also_about": names[order[1]] if best_per_point[order[1]] >= min_score else "",
            "speaker": speaker,
            "role": r["role"],
            "highlight": f"{speaker}: {short_point(texts[center])}",
            "central_sentence": texts[center],
            "question": r["question"],
            "question_start": hms(q_start), "question_end": hms(q_end),
            "answer_clip_start": hms(a_start), "answer_clip_end": hms(a_end),
            "answer_clip_s": round(a_end - a_start, 1),
            "q_start_s": round(q_start, 2), "q_end_s": round(q_end, 2),
            "a_start_s": a_start, "a_end_s": a_end,
            "video_drive_path": drive_path(rel_video),
            "transcript_drive_path": drive_path(r["source_file"]),
            "video_title": r["title"], "date": r["date"],
            "full_answer": r["answer"],
            "include": "yes",
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["_order"] = out["central_point"].map({n: i for i, n in enumerate(names)})
    out = out.sort_values(["_order", "score"], ascending=[True, False]).drop(columns="_order")
    out.insert(1, "rank_in_point", out.groupby("central_point").cumcount() + 1)
    return out.reset_index(drop=True)


def folder_name(point: str) -> str:
    """A central point's name as a folder name: "Irina's school / center: needs & plans" ->
    "Irina's school - center - needs & plans" (no / \\ : * ? " < > | which Mac/Windows/Drive reject)."""
    name = re.sub(r'\s*[/\\:*?"<>|]+\s*', " - ", point.strip())
    name = re.sub(r"(\s-\s)+", " - ", re.sub(r"\s+", " ", name)).strip(" -.")
    return name or "central point"


CSV_COLUMNS = [
    "order", "central_point", "score", "speaker", "role", "highlight", "central_sentence", "question",
    "question_start", "question_end", "answer_clip_start", "answer_clip_end", "answer_clip_s",
    "q_start_s", "q_end_s", "a_start_s", "a_end_s", "video_drive_path", "transcript_drive_path",
    "video_title", "date", "also_about", "full_answer",
]


def save_point_csv(df: pd.DataFrame, point: str, out_root: Path) -> Path:
    """Write the included clips of one central point to <out_root>/<point>/clips.csv; returns the path.

    Written to a temporary file first and moved into place, so Google Drive never syncs a half-written file.
    """
    import shutil
    import tempfile

    rows = df[(df["central_point"] == point) & df["include"].eq("yes")].copy()
    if rows.empty:
        raise ValueError(f"No included clips for “{point}”.")
    rows = rows.sort_values("score", ascending=False)
    rows["order"] = range(1, len(rows) + 1)
    folder = Path(out_root) / folder_name(point)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8", newline="") as fh:
        rows[[c for c in CSV_COLUMNS if c in rows]].to_csv(fh, index=False)
        tmp = fh.name
    dest = folder / "clips.csv"
    shutil.move(tmp, dest)
    return dest


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Answers and people per central point."""
    return (df.groupby("central_point", sort=False)
              .agg(answers=("speaker", "size"), people=("speaker", "nunique"),
                   answer_seconds=("answer_clip_s", "sum"))
              .reset_index())


def main() -> None:
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="Write the central-points master CSV.")
    ap.add_argument("-o", "--out", default="central_points.csv")
    ap.add_argument("--min-score", type=float, default=0.70)
    args = ap.parse_args()

    here = Path(__file__).resolve()
    sys.path[:0] = [str(here.parent), str(here.parents[1] / "embeddings"), str(here.parents[1])]
    import qa_pairs
    from embedder import Embedder
    from montage import find_video_for_srt
    from project_config import ConfigError, content_dir

    try:
        root = content_dir()
    except ConfigError:
        root = None

    def video_path(source_file: str) -> str:
        if root is None:
            return ""
        v = find_video_for_srt(root / source_file)
        return str(v.relative_to(root)) if v else ""

    emb = Embedder()
    df = find_central_points(qa_pairs.load_pairs(), emb._embed, min_score=args.min_score, video_path=video_path,
                             on_progress=lambda d, t: print(f"\rembedding sentences {d}/{t}", end="", flush=True))
    print()
    df.to_csv(args.out, index=False)
    print(summary(df).to_string(index=False))
    print(f"\n{len(df)} answers -> {args.out}")


if __name__ == "__main__":
    main()
