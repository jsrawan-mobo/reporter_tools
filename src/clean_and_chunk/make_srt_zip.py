"""Collect every *_optimized.srt under the Google Drive content folder into a zip
in clean_and_chunk/data/, ready for run.py.

Read-only on Google Drive: files are only read, never changed, moved or deleted.
Paths inside the zip are relative to the content folder (e.g.
"<collection>/<date>_<role>_<name>_<collection>/<name>.wav_optimized.srt"),
which is the layout run.py reads its metadata from.

    poetry run python src/clean_and_chunk/make_srt_zip.py              # make the zip
    poetry run python src/clean_and_chunk/make_srt_zip.py --dry-run    # only list what would go in
    poetry run python src/clean_and_chunk/make_srt_zip.py --src "/path/to/content"

The content folder comes from content_dir in config.toml (repo root); --src overrides it.

The new zip is named optimized_srts_<date-time>.zip. run.py uses the newest zip in
data/, so after this just run:  poetry run python src/clean_and_chunk/run.py
Older zips are kept; delete them yourself when you no longer need them.

Transcripts made in the dashboard's "Add videos" tab are saved in <output_dir>/transcripts/ (the input
folder is read-only) under the same folder path as their video; they are added to the zip too, and win
over a transcript with the same path in the content folder.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(1, str(Path(__file__).parents[1]))  # src/, for project_config
import config as C  # noqa: E402  (same SRT_PATTERN and data/ folder as run.py)
from project_config import ConfigError, content_dir  # noqa: E402


def find_srts(src: Path) -> list[Path]:
    """Every transcript file under src, in every subfolder, sorted."""
    pattern = re.compile(C.SRT_PATTERN, re.I)
    found = []
    for folder, subfolders, files in os.walk(src, onerror=lambda e: print(f"  can't open: {e.filename}", file=sys.stderr)):
        subfolders[:] = sorted(d for d in subfolders if not d.startswith(".") and d != "__MACOSX")
        for name in files:
            if not name.startswith(".") and pattern.search(name):
                found.append(Path(folder) / name)
    return sorted(found)


def added_transcripts() -> dict[str, Path]:
    """Transcripts saved by the dashboard's Add videos tab (see src/scripts/add_videos.py)."""
    try:
        from project_config import output_dir
        root = output_dir() / "transcripts"
    except (ConfigError, OSError):
        return {}
    if not root.is_dir():
        return {}
    pattern = re.compile(C.SRT_PATTERN, re.I)
    return {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*.srt"))
            if pattern.search(p.name) and p.relative_to(root).parts[0] != "_outside-input"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", help="content folder to search (default: content_dir in config.toml)")
    ap.add_argument("--out", help="zip to write (default: data/optimized_srts_<date-time>.zip)")
    ap.add_argument("--dry-run", action="store_true", help="list the files that would go in the zip; write nothing")
    a = ap.parse_args()

    try:
        src = Path(a.src).expanduser() if a.src else content_dir()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    if not src.is_dir():
        print(f"Folder not found: {src}\nIs Google Drive for Desktop running and signed in?", file=sys.stderr)
        return 1

    print(f"Searching {src} ...")
    files = {p.relative_to(src).as_posix(): p for p in find_srts(src)}   # path in the zip -> file
    added = added_transcripts()
    if added:
        print(f"+ {len(added)} transcript(s) added in the dashboard (output folder)")
        files.update(added)
    if not files:
        print("No *_optimized.srt files found.", file=sys.stderr)
        return 1

    by_folder = Counter(name.split("/")[0] if "/" in name else "(top level)" for name in files)
    print(f"Found {len(files)} transcript(s):")
    for folder, n in sorted(by_folder.items()):
        print(f"  {n:4}  {folder}")

    if a.dry_run:
        print()
        for name in sorted(files):
            print("  " + name)
        print("\nDry run: nothing written.")
        return 0

    out = Path(a.out).expanduser() if a.out else C.DATA_DIR / f"optimized_srts_{datetime.now():%Y%m%d-%H%M%S}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".part")  # a half-written zip never looks finished

    failed = []
    try:
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for i, (arcname, p) in enumerate(sorted(files.items()), 1):
                try:
                    z.write(p, arcname)  # Drive for Desktop fetches online-only files on read
                except OSError as e:
                    failed.append((arcname, e))
                    print(f"  FAILED {arcname}: {e}", file=sys.stderr)
                if i % 25 == 0 or i == len(files):
                    print(f"  {i}/{len(files)} added")
        partial.replace(out)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise

    print(f"\nWrote {out} ({out.stat().st_size / 1024:.0f} KB, {len(files) - len(failed)} file(s))")
    if failed:
        print(f"{len(failed)} file(s) could not be read (listed above) - are you online? Run again to retry.")
        return 1
    if not os.environ.get("CONTENT_DIR"):  # run by hand (not by build-search-index.sh in Docker)
        print("Next:  poetry run python src/clean_and_chunk/run.py   (or ./build-search-index.sh --local --skip-zip)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
