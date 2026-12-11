"""Give a flat transcripts zip (every .srt in one folder, e.g. a Drive "download folder") back its folder
structure, so collection / role / date can be read from the path and each transcript's video is found.

Each *_optimized.srt in the flat zip is matched by file name to the Google Drive content folder
(config.toml content_dir) -- only names are listed, nothing is downloaded:
  1. a transcript with the same name                        -> its folder
  2. the same name without "Copy of " / "(1)"                -> its folder
  3. a video with the same stem (X.wav_optimized.srt -> X.mp4) -> its folder
  4. no match                                              -> Unsorted/<name>   (collection "Unsorted")
The file inside the new zip keeps its original name, so duplicates are still found and dropped by run.py.

    poetry run python src/clean_and_chunk/restructure_zip.py data/HFunds_All_Transcription-20261128.zip
    -> src/clean_and_chunk/data/HFunds_All_Transcription-20261128_structured.zip  (+ a mapping .csv beside it)
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import config as C  # noqa: E402
from project_config import content_dir  # noqa: E402

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
COPY = re.compile(r"^copy of\s+", re.I)
NUMBERED = re.compile(r"\s*\(\d+\)(?=\.srt$)", re.I)
SRT_SUFFIX = re.compile(r"(\.wav)?(_optimized)?(\(\d+\))?\.srt$", re.I)


def clean_name(name: str) -> str:
    return NUMBERED.sub("", COPY.sub("", name))


def index_content(root: Path) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """({srt file name (lower): [folders]}, {video stem (lower): [folders]}), folders relative to root."""
    srts, videos = {}, {}
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        rel = os.path.relpath(folder, root)
        rel = "" if rel == "." else rel.replace(os.sep, "/")
        for f in files:
            low = f.lower()
            if low.endswith(".srt"):
                srts.setdefault(low, []).append(rel)
            elif Path(low).suffix in VIDEO_EXTS:
                videos.setdefault(Path(low).stem, []).append(rel)
    return srts, videos


def best_folder(folders: list[str], stem: str, videos: dict[str, list[str]]) -> str:
    """When a name is in several folders: the one with its video, then not a temp/copy folder, then shortest."""
    with_video = set(videos.get(stem, []))
    copyish = lambda f: sum(bool(re.search(p, f, re.I)) for p in C.COPY_MARKERS)  # noqa: E731
    return sorted(folders, key=lambda f: (f not in with_video, copyish(f), len(f), f))[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", help="the flat zip")
    ap.add_argument("--out", help="output zip (default: <name>_structured.zip in clean_and_chunk/data/)")
    a = ap.parse_args()

    src = Path(a.zip).expanduser().resolve()
    out = Path(a.out) if a.out else C.DATA_DIR / f"{src.stem}_structured.zip"
    root = content_dir()
    print(f"Listing file names in {root} ...", flush=True)
    srts, videos = index_content(root)
    print(f"  {len(srts)} transcripts, {len(videos)} videos", flush=True)

    pat = re.compile(C.SRT_PATTERN, re.I)
    rows, how_counts = [], {}
    tmp = out.with_suffix(".tmp")
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            name = info.filename
            base = name.rsplit("/", 1)[-1]
            if info.is_dir() or "__MACOSX" in name or base.startswith("._") or not pat.search(base):
                continue
            plain = clean_name(base)
            stem = SRT_SUFFIX.sub("", plain).lower()
            if base.lower() in srts:
                folder, how = best_folder(srts[base.lower()], stem, videos), "same name"
            elif plain.lower() in srts:
                folder, how = best_folder(srts[plain.lower()], stem, videos), "name without Copy of / (n)"
            elif stem in videos:
                folder, how = best_folder(videos[stem], stem, videos), "video with the same name"
            else:
                folder, how = "Unsorted", "no match"
            arc = f"{folder}/{base}" if folder else base
            zout.writestr(arc, zin.read(info))
            rows.append({"file": base, "folder": folder, "matched_by": how})
            how_counts[how] = how_counts.get(how, 0) + 1
    tmp.replace(out)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "folder", "matched_by"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["folder"], r["file"])))
    print(f"Wrote {out}  ({len(rows)} transcripts)")
    for how, n in sorted(how_counts.items(), key=lambda x: -x[1]):
        print(f"  {n:4}  {how}")
    print(f"Mapping: {out.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
