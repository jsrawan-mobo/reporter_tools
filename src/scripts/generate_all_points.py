"""Make the CSV and the video for every central point, into output_dir (see config.toml). Resumable.

Runs on your computer (not in Docker): reading a cloud-only Drive video downloads it. Points that need
the least downloading go first, so finished folders appear early; each video downloads once even when
several points use it. Finished points are remembered in .batch/state.json, so after an interruption
(sleep, network, Ctrl+C) just run it again and it carries on.

    poetry run python src/scripts/generate_all_points.py                  # all points
    poetry run python src/scripts/generate_all_points.py --dry-run        # what it would do, and the download size
    poetry run python src/scripts/generate_all_points.py --points "Someone helped us" "Trauma & mental health"
    poetry run python src/scripts/generate_all_points.py --no-burn-captions   # captions only in the .srt files
    poetry run python src/scripts/generate_all_points.py --question none      # answers only (default: question once)
    poetry run python src/scripts/generate_all_points.py --master-csv reviewed.csv   # use your reviewed CSV
    poetry run python src/scripts/generate_all_points.py --force          # redo finished points too

Start it so it keeps going (and the Mac stays awake): ./generate-all.sh
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # quiet the embedding model when ffmpeg starts
HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "embeddings"), str(HERE.parents[1])]

import pandas as pd  # noqa: E402

import central_points as CP  # noqa: E402
import point_video as PV  # noqa: E402
from drive_local import human, make_local, online_only  # noqa: E402
from project_config import content_dir, output_dir  # noqa: E402

STATE = REPO / ".batch" / "state.json"


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}", flush=True)


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def save_state(state: dict) -> None:
    STATE.parent.mkdir(exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE)


def finished(point: str, state: dict, out_root: Path) -> bool:
    folder = out_root / CP.folder_name(point)
    name = CP.folder_name(point)
    files = [f"{name}.mp4", f"{name}.srt", f"{name}_highlights.srt", f"{name}.mp3", "clips.csv", "clips"]
    return state.get(point, {}).get("status") == "done" and all((folder / f).exists() for f in files)


def download(video: Path, root: Path, tries: int = 3) -> None:
    """Download one cloud-only video, logging every ~10%; retries if Drive hiccups."""
    for attempt in range(1, tries + 1):
        try:
            last = [-1]

            def progress(done: int, total: int) -> None:
                pct = int(100 * done / total) if total else 0
                if pct // 10 != last[0]:
                    last[0] = pct // 10
                    log(f"    {video.name}: {human(done)} / {human(total)} ({pct}%)")

            make_local(video, str(video.relative_to(root)), on_progress=progress, poll_s=5.0)
            return
        except Exception as exc:  # noqa: BLE001
            log(f"    download problem ({attempt}/{tries}): {exc}")
            if attempt == tries:
                raise
            time.sleep(60)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", nargs="*", help="only these central points (default: all)")
    ap.add_argument("--master-csv", help="use this (reviewed) master CSV instead of matching again")
    ap.add_argument("--force", action="store_true", help="redo points that are already finished")
    ap.add_argument("--dry-run", action="store_true", help="show the plan and download size, change nothing")
    ap.add_argument("--size", default="1280x720", choices=["1280x720", "1920x1080"])
    ap.add_argument("--no-burn-captions", dest="burn_captions", action="store_false",
                    help="don't draw the transcript on the video (it's always in the .srt too)")
    ap.add_argument("--question", default="once", choices=PV.QUESTION_MODES,
                    help="the interviewer's question: once at the start (default), none, or before each answer")
    args = ap.parse_args()

    root, out_root = content_dir(), output_dir()
    log(f"Drive content folder: {root}")
    log(f"Saving to:            {out_root}")

    if args.master_csv:
        df = pd.read_csv(args.master_csv, keep_default_na=False)
        for col in ("score", "q_start_s", "q_end_s", "a_start_s", "a_end_s", "answer_clip_s"):
            df[col] = pd.to_numeric(df[col])
        log(f"Using reviewed CSV {args.master_csv}: {len(df)} rows")
    else:
        import qa_pairs
        from embedder import Embedder
        from montage import find_video_for_srt

        def rel_video(source_file: str) -> str:
            v = find_video_for_srt(root / source_file)
            return str(v.relative_to(root)) if v else ""

        df = CP.find_central_points(qa_pairs.load_pairs(), Embedder()._embed, video_path=rel_video)
        log(f"Matched {len(df)} answers to {df['central_point'].nunique()} central points (defaults, all included)")

    sentences = pd.read_parquet(CP.OUTPUT / "sentences.parquet")
    state = load_state()
    points = [p for p in dict.fromkeys(df["central_point"]) if not args.points or p in args.points]
    if args.points and set(args.points) - set(points):
        log(f"Unknown point(s): {sorted(set(args.points) - set(points))}")
    todo = [p for p in points if args.force or not finished(p, state, out_root)]
    log(f"{len(points) - len(todo)} point(s) already finished, {len(todo)} to do")

    def videos_of(point: str) -> list[Path]:
        rows = PV.point_rows(df, point)
        vs = [PV.video_on_disk(p, root) for p in rows["video_drive_path"]]
        return list(dict.fromkeys(v for v in vs if v is not None and v.exists()))

    cloud_cache: dict[Path, bool] = {}

    def needs(point: str) -> int:
        total = 0
        for v in videos_of(point):
            if v not in cloud_cache:
                cloud_cache[v] = online_only(v)
            if cloud_cache[v]:
                total += v.stat().st_size
        return total

    if args.dry_run:
        all_cloud = {v for p in todo for v in videos_of(p) if needs(p) >= 0 and cloud_cache.get(v)}
        for p in sorted(todo, key=needs):
            log(f"  {p}: {len(PV.point_rows(df, p))} clips, downloads {human(needs(p)) if needs(p) else 'nothing'}")
        log(f"Total to download (each video once): {human(sum(v.stat().st_size for v in all_cloud))}")
        return 0

    size = (1920, 1080) if args.size == "1920x1080" else (1280, 720)
    failed = []
    while todo:
        point = min(todo, key=needs)               # least new downloading first
        todo.remove(point)
        rows = PV.point_rows(df, point)
        log(f"=== {point}: {len(rows)} clips, {rows['speaker'].nunique()} people")
        state[point] = {"status": "running", "started": datetime.now().isoformat(timespec="seconds")}
        save_state(state)
        try:
            csv_path = CP.save_point_csv(df, point, out_root)
            log(f"  CSV  -> {csv_path}")
            for v in videos_of(point):
                if cloud_cache.get(v, True) and online_only(v):
                    log(f"  downloading {v.relative_to(root)} ({human(v.stat().st_size)})")
                    download(v, root)
                cloud_cache[v] = False
            result = PV.build_point_video(
                rows, point, out_root, root,
                lambda src, s, e: PV.captions_from_sentences(sentences, src, s, e),
                size=size, burn_captions=args.burn_captions, question=args.question,
                on_progress=lambda d, n, name: log(f"  cutting {d}/{n} {name}") if d % 5 == 0 or d == n else None,
            )
            log("  saved " + ", ".join(p.name for p in result.values())
                + f" ({len(list(result['clips'].glob('*.mp4')))} clip files)")
            state[point] = {"status": "done", "finished": datetime.now().isoformat(timespec="seconds"),
                            "clips": len(rows), "folder": str(result["video"].parent)}
        except Exception as exc:  # noqa: BLE001
            log(f"  FAILED: {exc}")
            state[point] = {"status": "failed", "error": str(exc)}
            failed.append(point)
        save_state(state)

    log(f"All done. {len(points) - len(failed)} finished, {len(failed)} failed{': ' + ', '.join(failed) if failed else ''}")
    if failed:
        log("Run the same command again to retry the failed ones.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
