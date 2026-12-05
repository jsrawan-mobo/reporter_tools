"""Rerank a central point's clips by judgement (a person or an LLM), then build the reranked video.

The similarity score that picks clips for generated-videos/ says how ON TOPIC an answer is, not how GOOD
it is, and its 10-15 s window can miss the best line. A reviewer reads every candidate with its
sentence timings and writes rerank.json: which clips to keep, a better start/end for each, the order
in the film, a highlight line, an optional opening question, and scores + a reason for every clip.
This script turns that file into the video.

    poetry run python src/scripts/rerank_points.py export "Someone helped us"   # what the reviewer reads
    poetry run python src/scripts/rerank_points.py template "Someone helped us" # a rerank.json to fill in
    poetry run python src/scripts/rerank_points.py build "Someone helped us"    # make the reranked video
    poetry run python src/scripts/rerank_points.py build --all
    poetry run python src/scripts/rerank_points.py status

Reads <output_dir>/<point>/clips.csv (made by generate-all / the Central points tab).
Writes <reranked_dir>/<point>/: rerank.json (the decisions), <point>.mp4 + clips/, .srt, _highlights.srt,
.mp3, clips.csv (the kept clips, in film order) and rerank.csv (every candidate with its scores and reason).

rerank.json:
{
  "point": "Someone helped us",
  "reviewer": "who judged it",
  "rubric": "1-5 each: on_topic, emotion, clarity, quotable",
  "opener": {"candidate": 3, "start": 27.0, "end": 32.0, "text": "Why did you decide to join the mission?"},
  "clips": [   # in film order
    {"candidate": 1, "speaker": "Speaker A", "start": 112.0, "end": 132.0,
     "highlight": "Speaker A: <the line that makes the point>", "scores": [5, 4, 5, 4], "reason": "..."}
  ],
  "dropped": [{"candidate": 4, "speaker": "Speaker B", "scores": [3, 2, 2, 2], "reason": "..."}]
}
"candidate" is the `order` column of the point's clips.csv in output_dir; "start"/"end" are seconds in
the source video ("opener" can be null for no question). A clip (or the opener) may borrow a candidate
of another point with "from_point": "Hope & dreams for the future".
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]

import pandas as pd  # noqa: E402

import central_points as CP  # noqa: E402
import point_video as PV  # noqa: E402
from drive_local import human, make_local, online_only  # noqa: E402
from project_config import content_dir, output_dir, reranked_dir  # noqa: E402

RUBRIC = "1-5 each: on_topic, emotion, clarity, quotable"


def candidates(point: str) -> pd.DataFrame:
    path = output_dir() / CP.folder_name(point) / "clips.csv"
    if not path.exists():
        raise SystemExit(f"No clips.csv for “{point}” in {output_dir()}: generate the point first.")
    df = pd.read_csv(path, keep_default_na=False)
    for col in ("score", "q_start_s", "q_end_s", "a_start_s", "a_end_s"):
        df[col] = pd.to_numeric(df[col])
    return df.set_index("order")


def all_points() -> list[str]:
    names = {CP.folder_name(p): p for p in CP.DEFAULT_POINTS}
    return [names[d.name] for d in sorted(output_dir().iterdir())
            if d.is_dir() and d.name in names and (d / "clips.csv").exists()]


def _sentences():
    return pd.read_parquet(CP.OUTPUT / "sentences.parquet")


def export(point: str, before: float = 25, after: float = 30) -> None:
    """Print each candidate with the sentences around it (Q = question, * = in the current clip)."""
    df, S = candidates(point), _sentences()
    print(f"# {point}: {len(df)} candidates\n")
    for order, r in df.iterrows():
        src = str(r["transcript_drive_path"])[len(CP.DRIVE_PREFIX) + 1:]
        s = S[S["source_file"] == src]
        lo, hi = min(r["q_start_s"], r["a_start_s"]) - 4, r["a_end_s"] + after
        lo = max(lo, r["a_start_s"] - before) if r["a_start_s"] - r["q_start_s"] > before else lo
        print(f"## [{order}] {r['speaker']} ({r['role'] or '?'}, {r['video_title']}) score {r['score']:.2f}"
              f"  clip {r['a_start_s']:.0f}-{r['a_end_s']:.0f}  question {r['q_start_s']:.0f}-{r['q_end_s']:.0f}")
        print(f"  Q: {r['question']}")
        for _, x in s[(s["source_start"] >= lo) & (s["source_start"] <= hi)].iterrows():
            t = x["source_start"]
            mark = "*" if r["a_start_s"] <= t < r["a_end_s"] else ("Q" if r["q_start_s"] <= t < r["q_end_s"] else " ")
            end = t + (x["end"] - x["start"])
            print(f"  {mark} {t:7.1f}-{end:7.1f}  {x['text']}")
        print()


def template(point: str) -> dict:
    df = candidates(point)
    return {"point": point, "reviewer": "", "rubric": RUBRIC, "opener": None,
            "clips": [{"candidate": int(o), "speaker": r["speaker"], "start": float(r["a_start_s"]),
                       "end": float(r["a_end_s"]), "highlight": r["highlight"], "scores": [0, 0, 0, 0],
                       "reason": ""} for o, r in df.iterrows()],
            "dropped": []}


def _ensure_local(videos: list[Path], root: Path) -> None:
    for v in dict.fromkeys(videos):
        if online_only(v):
            print(f"  downloading {v.relative_to(root)} ({human(v.stat().st_size)}) ...", flush=True)
            make_local(v, str(v.relative_to(root)), poll_s=5.0)


def build(point: str, size=(1280, 720), burn_captions: bool = True) -> Path:
    folder = reranked_dir() / CP.folder_name(point)
    decisions = json.loads((folder / "rerank.json").read_text())
    df, root = candidates(point), content_dir()
    others: dict[str, pd.DataFrame] = {}

    def table(c: dict) -> pd.DataFrame:
        src = c.get("from_point")
        if not src or src == point:
            return df
        if src not in others:
            others[src] = candidates(src)
        return others[src]

    def row(c: dict, speaker: str | None) -> pd.Series:
        cand, t = c["candidate"], table(c)
        if cand not in t.index:
            raise SystemExit(f"{point}: candidate {cand} isn't in {c.get('from_point') or point}'s clips.csv "
                             "(was the point regenerated?)")
        r = t.loc[cand].copy()
        if speaker and speaker != r["speaker"]:
            raise SystemExit(f"{point}: candidate {cand} is {r['speaker']}, rerank.json says {speaker} "
                             "(clips.csv changed since the review; check the decisions)")
        r["q_start_s"] = r["q_end_s"] = 0.0       # question handled by the opener
        return r

    film = []
    op = decisions.get("opener")
    if op:
        r = row(op, None)
        r["speaker"], r["highlight"] = "Question", op.get("text", "")
        r["a_start_s"], r["a_end_s"] = float(op["start"]), float(op["end"])
        film.append(r)
    for c in decisions["clips"]:
        r = row(c, c.get("speaker"))
        r["a_start_s"], r["a_end_s"] = float(c["start"]), float(c["end"])
        r["highlight"] = c.get("highlight") or r["highlight"]
        if r["a_end_s"] <= r["a_start_s"]:
            raise SystemExit(f"{point}: candidate {c['candidate']} ends before it starts")
        film.append(r)
    rows = pd.DataFrame(film).reset_index(drop=True)

    _ensure_local([PV.video_on_disk(p, root) for p in rows["video_drive_path"]], root)
    S = _sentences()
    result = PV.build_point_video(rows, point, reranked_dir(), root,
                                  lambda src, s, e: PV.captions_from_sentences(S, src, s, e),
                                  size=size, burn_captions=burn_captions, question="none",
                                  on_progress=lambda d, n, name: print(f"  cutting {d}/{n} {name}", flush=True))

    # every candidate with its verdict, best first
    verdicts = []
    for kept, items in ((True, decisions["clips"]), (False, decisions.get("dropped", []))):
        for pos, c in enumerate(items, 1):
            r = table(c).loc[c["candidate"]]
            sc = list(c.get("scores") or [0, 0, 0, 0])
            verdicts.append({"candidate": c["candidate"], "from_point": c.get("from_point", ""),
                             "speaker": r["speaker"], "kept": "yes" if kept else "no",
                             "film_order": pos if kept else "", "rerank_total": sum(sc),
                             "on_topic": sc[0], "emotion": sc[1], "clarity": sc[2], "quotable": sc[3],
                             "similarity_score": r["score"], "similarity_rank": c["candidate"],
                             "reason": c.get("reason", ""), "start_s": c.get("start", r["a_start_s"]),
                             "end_s": c.get("end", r["a_end_s"]), "highlight": c.get("highlight", ""),
                             "video_drive_path": r["video_drive_path"]})
    pd.DataFrame(verdicts).sort_values("rerank_total", ascending=False).to_csv(folder / "rerank.csv", index=False)
    return result["video"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["export", "template", "build", "status"])
    ap.add_argument("points", nargs="*")
    ap.add_argument("--all", action="store_true", help="every point that has a rerank.json (build)")
    ap.add_argument("--size", default="1280x720", choices=["1280x720", "1920x1080"])
    ap.add_argument("--no-burn-captions", dest="burn", action="store_false")
    args = ap.parse_args()

    if args.action == "status":
        for p in all_points():
            f = reranked_dir() / CP.folder_name(p)
            has_json, has_vid = (f / "rerank.json").exists(), (f / f"{CP.folder_name(p)}.mp4").exists()
            print(f"  {'video' if has_vid else 'json ' if has_json else '-    '}  {p}")
        return 0
    if args.action == "export":
        for p in args.points or all_points():
            export(p)
        return 0
    if args.action == "template":
        for p in args.points:
            f = reranked_dir() / CP.folder_name(p) / "rerank.json"
            if f.exists():
                print(f"exists, not overwritten: {f}")
                continue
            f.parent.mkdir(exist_ok=True)
            f.write_text(json.dumps(template(p), indent=2, ensure_ascii=False))
            print(f"wrote {f}")
        return 0
    points = args.points or ([p for p in all_points()
                              if (reranked_dir() / CP.folder_name(p) / "rerank.json").exists()] if args.all else [])
    if not points:
        ap.error("name the point(s) to build, or --all")
    size = (1920, 1080) if args.size == "1920x1080" else (1280, 720)
    failed = []
    for p in points:
        print(f"=== {p}", flush=True)
        try:
            print(f"  saved {build(p, size, args.burn)}")
        except (Exception, SystemExit) as exc:  # noqa: BLE001
            print(f"  FAILED: {exc}")
            failed.append(p)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
