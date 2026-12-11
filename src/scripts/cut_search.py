"""Search results -> video clips: copy the source videos to this computer, then cut every result out.

    # search and cut in one go (reranked top 10, interviews only)
    poetry run python src/scripts/cut_search.py "What is your hope for the future?" -k 10 --interviews-only

    # or cut a saved search: from search.py --csv, or the dashboard's Search "Download CSV"
    poetry run python src/embeddings/search.py "hope for the future" -k 20 --csv hope.csv
    poetry run python src/scripts/cut_search.py --csv hope.csv --join

    # see what it would do (videos, sizes, online-only in Drive) without copying or cutting
    poetry run python src/scripts/cut_search.py "hope for the future" --dry-run

Steps:
  1. Results: run the search (reranked, like the dashboard) or read --csv. Edit the CSV to drop rows or change
     "Start (s)" / "End (s)" before cutting.
  2. Copy each needed source video, once, from the input folder (content_dir) to a local folder
     (--videos-cache, default outputs/source-videos in this repo, on this computer), keeping its path. One way only: the original is just
     read, never written, touched or synced back. Already have the videos locally (e.g. an rsync of the input
     folder)? Point --videos-dir at that copy and nothing is copied.
  3. Cut every result into its own MP4 (cuts moved to the nearest pause, captions drawn on unless --no-captions),
     and with --join also one video of all clips in order.

Output: <output_dir>/search-clips/<question>-<date-time>/
  clips/01 <speaker> 12-34.mp4 ...   one file per result
  <question>.mp4                     with --join
  clips.csv                          every result with its video, times and clip file
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "src" / "embeddings"))

from montage import Clip, find_video_for_srt, render_clip, snap_clip, _run  # noqa: E402
from project_config import content_dir, output_dir  # noqa: E402

SENTENCES = REPO / "src" / "clean_and_chunk" / "output" / "sentences.parquet"


def slug(text: str, n: int = 50) -> str:
    s = re.sub(r"[^\w\- ]+", "", str(text)).strip()
    return re.sub(r"\s+", " ", s)[:n].strip() or "search"


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def inside(path: Path, root: Path) -> bool:
    path, root = path.resolve(), root.resolve()
    return path == root or root in path.parents


# ---- 1. results -------------------------------------------------------------------------------------------------

def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    need = {"Source", "Start (s)", "End (s)"}
    if rows and not need <= set(rows[0]):
        raise SystemExit(f"{path.name} needs the columns {sorted(need)} (from search.py --csv or the dashboard).")
    return rows


# ---- 2. videos --------------------------------------------------------------------------------------------------

def online_only(path: Path) -> bool:
    try:
        from drive_local import online_only as check
        return check(path)
    except Exception:
        return False


def local_copy(video: Path, root: Path, cache: Path, log=print) -> Path:
    """Copy one video from the input folder into the cache (same relative path); reuse a complete copy."""
    target = cache / video.relative_to(root)
    size = video.stat().st_size
    if target.exists() and target.stat().st_size == size:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    log(f"  copying {video.name} ({human(size)}){' - downloading from Drive first' if online_only(video) else ''} ...")
    with open(video, "rb") as src, open(partial, "wb") as dst:      # the original is opened read-only
        shutil.copyfileobj(src, dst, 16 * 1024 * 1024)
    partial.replace(target)
    return target


# ---- 3. captions ------------------------------------------------------------------------------------------------

def load_sentences():
    if not SENTENCES.exists():
        return None
    import pandas as pd

    return pd.read_parquet(SENTENCES, columns=["source_file", "source_start", "start", "end", "text", "is_filler"])


def captions_for(sentences, source_file: str, start: float, end: float) -> list:
    """[(start, end, text)] in video seconds for the sentences spoken between start and end."""
    if sentences is None:
        return []
    s = sentences[(sentences["source_file"] == source_file) & ~sentences["is_filler"]]
    begin = s["source_start"]
    finish = begin + (s["end"] - s["start"])
    s = s[(finish > start) & (begin < end)]
    return [(float(b), float(b + (e - a)), t) for b, a, e, t in zip(s["source_start"], s["start"], s["end"], s["text"])]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="?", help="the question to search for (or use --csv)")
    ap.add_argument("--csv", help="cut these results instead of searching (search.py --csv or the dashboard's CSV)")
    ap.add_argument("-k", type=int, default=10, help="number of results to cut (default 10)")
    ap.add_argument("--interviews-only", action="store_true", help="only interview chunks")
    ap.add_argument("--no-rerank", dest="rerank", action="store_false", help="embedding order only")
    for f in ("collection", "role", "speaker"):
        ap.add_argument(f"--{f}", help=f"only results with this {f}")
    ap.add_argument("--videos-dir", help="a local copy of the input folder (e.g. from rsync): cut from it, copy nothing")
    ap.add_argument("--no-copy", dest="copy", action="store_false",
                    help="cut straight from the input folder (read-only) instead of copying the videos first")
    ap.add_argument("--videos-cache", help="where to copy source videos (default: outputs/source-videos in the repo, local disk)")
    ap.add_argument("--out", help="output folder (default: <output_dir>/search-clips/<question>-<date-time>)")
    ap.add_argument("--join", action="store_true", help="also join all clips into one video, in result order")
    ap.add_argument("--pad", type=float, default=0.0, help="seconds added before and after each clip")
    ap.add_argument("--no-snap", dest="snap", action="store_false", help="don't move cuts to the nearest pause")
    ap.add_argument("--no-captions", dest="captions", action="store_false", help="don't draw captions on")
    ap.add_argument("--size", default="1280x720", help="video size, e.g. 1920x1080 (default 1280x720)")
    ap.add_argument("--dry-run", action="store_true", help="list videos and clips, copy and cut nothing")
    a = ap.parse_args()
    if not a.query and not a.csv:
        ap.error("give a question or --csv")

    # 1. results
    if a.csv:
        rows = read_csv(Path(a.csv).expanduser())
        title = a.query or Path(a.csv).stem
    else:
        from search import run_search

        filters = {"collection": a.collection, "role": a.role, "speaker": a.speaker,
                   "content_type": "interview" if a.interviews_only else None}
        print(f"Searching: {a.query}")
        rows = run_search(a.query, a.k, a.rerank, **filters)
        title = a.query
    rows = [r for r in rows if r.get("Source")][: a.k if not a.csv else None]
    if not rows:
        raise SystemExit("No results to cut.")

    # 2. which videos
    content = content_dir()
    root = Path(a.videos_dir).expanduser() if a.videos_dir else content
    out_root = output_dir()
    cache = Path(a.videos_cache).expanduser() if a.videos_cache else REPO / "outputs" / "source-videos"
    out = Path(a.out).expanduser() if a.out else out_root / "search-clips" / f"{slug(title)}-{datetime.now():%Y%m%d-%H%M}"
    for name, folder in (("--out", out), ("--videos-cache", cache)):
        if inside(folder, content):
            raise SystemExit(f"{name} {folder} is inside the input folder; originals are read-only. Pick another folder.")

    videos: dict[str, Path | None] = {}
    for r in rows:
        if r["Source"] not in videos:
            videos[r["Source"]] = find_video_for_srt(root / r["Source"])
    found = {v for v in videos.values() if v}
    missing = [s for s, v in videos.items() if v is None]
    total = sum(v.stat().st_size for v in found)
    print(f"\n{len(rows)} clips from {len(found)} videos ({human(total)}) in {root}")
    for v in sorted(found):
        flag = "  [online-only in Drive]" if not a.videos_dir and online_only(v) else ""
        print(f"  {v.relative_to(root)}  {human(v.stat().st_size)}{flag}")
    if missing:
        print(f"No video found next to {len(missing)} transcript(s) (their clips are skipped):")
        for s in missing:
            print(f"  {s}")
    for i, r in enumerate(rows, 1):
        print(f"  {i:2d}. {r.get('Speaker') or r.get('Video')}  {r.get('Start')}-{r.get('End')}  {str(r.get('Text', ''))[:70]}")
    if a.dry_run:
        print("\nDry run: nothing copied or cut.")
        return 0

    # copy videos locally (unless they already are)
    local: dict[Path, Path] = {}
    if a.videos_dir or not a.copy:
        local = {v: v for v in found}
    else:
        print(f"\nCopying videos to {cache} (originals are only read) ...")
        for v in sorted(found):
            local[v] = local_copy(v, root, cache)

    # 3. cut
    w, h = (int(x) for x in a.size.lower().split("x"))
    sentences = load_sentences() if a.captions else None
    (out / "clips").mkdir(parents=True, exist_ok=True)
    print(f"\nCutting {len(rows)} clips into {out}")
    made, report = [], []
    for i, r in enumerate(rows, 1):
        video = videos.get(r["Source"])
        entry = {**r, "video": str(video.relative_to(root)) if video else "", "clip_file": ""}
        if video is None:
            report.append({**entry, "status": "no video"})
            continue
        start = max(0.0, float(r["Start (s)"]) - a.pad)
        end = float(r["End (s)"]) + a.pad
        who = slug(r.get("Speaker") if r.get("Speaker") not in (None, "", "None") else r.get("Video") or "clip", 30)
        name = f"{i:02d} {who} {int(start) // 60:02d}-{int(start) % 60:02d}.mp4"
        clip = Clip(local[video], start, end, captions_for(sentences, r["Source"], start, end), name)
        try:
            if a.snap:
                clip = snap_clip(clip)
            render_clip(clip, out / "clips" / name, (w, h), captions=a.captions)
            made.append(out / "clips" / name)
            print(f"  {i:2d}/{len(rows)}  {name}  ({clip.end - clip.start:.0f}s)")
            report.append({**entry, "clip_file": f"clips/{name}", "clip_start_s": round(clip.start, 2),
                           "clip_end_s": round(clip.end, 2), "status": "ok"})
        except Exception as exc:  # one bad clip shouldn't stop the rest
            print(f"  {i:2d}/{len(rows)}  FAILED {name}: {exc}")
            report.append({**entry, "status": f"failed: {exc}"})

    if a.join and made:
        joined = out / f"{slug(title)}.mp4"
        listing = out / "clips" / ".parts.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in made))
        _run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
              "-c", "copy", "-movflags", "+faststart", str(joined)])
        listing.unlink()
        print(f"Joined {len(made)} clips -> {joined.name}")

    fields = list(dict.fromkeys(k for e in report for k in e))
    with open(out / "clips.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fields)
        wr.writeheader()
        wr.writerows(report)
    print(f"\nDone: {len(made)}/{len(rows)} clips in {out}")
    return 0 if made else 1


if __name__ == "__main__":
    sys.exit(main())
