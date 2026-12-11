"""Add a video: check it, transcribe + translate it, save the transcripts, and (optionally) add it to search.

Used by the dashboard's "① Add videos" tab; also works from Python:

    from add_videos import check_video, transcribe_and_save, update_search
    info = check_video("Folder/Interview.mp4", input_root, output_root)
    saved = transcribe_and_save(info, output_root)
    update_search(output_root)              # re-chunk + embed only what changed

The input folder is never written to. Transcripts go to
    <output>/transcripts/<the video's folder inside the input>/
        <name>_optimized.srt   English, short lines (this one is searchable)
        <name>.srt             English, as whisper wrote it
        <name>.<lang>.srt      the original language (when it isn't English)
Keeping the video's folder path means search and video cutting find the video in the input
folder exactly as they do for transcripts that sit next to their video.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "src")]

import transcribe_video as tv  # noqa: E402
from montage import VIDEO_EXTS  # noqa: E402

TRANSCRIPTS = "transcripts"           # folder inside the output folder
OTHER = "_outside-input"              # videos that aren't in the input folder
DATA_DIR = REPO / "src" / "clean_and_chunk" / "data"
ADDED_ZIP_PREFIX = "with_added_"
_LANG_LINE = re.compile(r"auto-detected language:\s*([a-z]{2,3})", re.I)

Log = Optional[Callable[[str], None]]


@dataclass
class VideoInfo:
    path: Path                         # where the video is (inside the app)
    shown: str                         # the path as the person typed / sees it
    rel: Optional[Path]                # path inside the input folder; None if outside it
    size: int = 0
    seconds: Optional[float] = None
    in_cloud: bool = False             # Google Drive "online only": downloaded before transcribing
    existing: list[str] = field(default_factory=list)   # transcripts already there
    out_folder: Path = Path()

    @property
    def searchable(self) -> bool:
        """Search and video cutting need the video in the input folder."""
        return self.rel is not None


def _host_to_app(value: str, input_root: Path, host_input: str) -> Path:
    """A path typed as the person sees it on their computer -> the path inside the app (Docker: /content)."""
    p = Path(value).expanduser()
    if host_input:
        host = Path(host_input).expanduser()
        try:
            return input_root / p.relative_to(host)
        except ValueError:
            pass
    return p


def clean_typed_path(value: str) -> str:
    """Paths dragged into a terminal or copied from Finder come quoted or with '\\ ' for spaces."""
    v = value.strip().strip('"').strip("'").strip()
    if "\\ " in v and not re.match(r"^[A-Za-z]:\\", v):
        v = v.replace("\\ ", " ")
    return v


def video_length(video: Path) -> Optional[float]:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                              str(video)], capture_output=True, text=True, timeout=60)
        return float(out.stdout.strip())
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return None


def check_video(value: str, input_root: Optional[Path], output_root: Path, host_input: str = "") -> VideoInfo:
    """Find the video and say where its transcripts will go. Raises FileNotFoundError / ValueError."""
    value = clean_typed_path(value)
    if not value:
        raise ValueError("Enter the path of a video.")
    if value.startswith(("http://", "https://")):
        raise ValueError("Links aren't supported here. Use the video's path: in Google Drive for Desktop, "
                         "right-click the file → Copy path (Mac: hold ⌥ Option → Copy … as Pathname).")
    p = Path(value).expanduser()
    if not p.is_absolute():
        if input_root is None:
            raise ValueError("The input folder isn't set, so use the video's full path.")
        p = input_root / p
    elif input_root is not None:
        p = _host_to_app(value, input_root, host_input)
    if p.is_dir():
        vids = sorted(x.name for x in p.iterdir() if x.suffix.lower() in VIDEO_EXTS and not x.name.startswith("."))
        hint = f" It has {len(vids)} video(s), e.g. {vids[0]}" if vids else " It has no videos."
        raise ValueError(f"That's a folder, not a video.{hint}")
    if not p.is_file():
        raise FileNotFoundError(f"No file at: {value}")
    if p.suffix.lower() not in VIDEO_EXTS + (".mp3", ".wav", ".m4a"):
        raise ValueError(f"{p.name} doesn't look like a video ({', '.join(VIDEO_EXTS)}).")

    rel = None
    if input_root is not None:
        try:
            rel = p.resolve().relative_to(input_root.resolve())
        except ValueError:
            rel = None
    out_folder = output_root / TRANSCRIPTS / (rel.parent if rel else Path(OTHER) / p.stem)

    existing = [x.name for x in p.parent.glob(f"{p.stem}*.srt")]
    existing += [f"(output) {x.name}" for x in out_folder.glob(f"{p.stem}*.srt")] if out_folder.is_dir() else []

    try:
        from drive_local import online_only
        cloud = online_only(p)
    except Exception:  # noqa: BLE001 - not on Drive, or no helper: treat as local
        cloud = False
    return VideoInfo(path=p, shown=value, rel=rel, size=p.stat().st_size,
                     seconds=None if cloud else video_length(p), in_cloud=cloud,
                     existing=existing, out_folder=out_folder)


def transcribe_and_save(info: VideoInfo, out_folder: Optional[Path] = None, model: str = tv.DEFAULT_MODEL,
                        language: str = "auto", translate: bool = True, keep_original: bool = True,
                        max_words: int = 7, on_progress: Optional[Callable[[str, int], None]] = None,
                        on_log: Log = None) -> dict:
    """Transcribe (and translate to English) and save the subtitles in out_folder (default info.out_folder).

    translate=False: one pass in the spoken language -> <name>.srt + <name>_optimized.srt.
    translate=True:  English -> <name>.srt + <name>_optimized.srt; with keep_original also the spoken
                     language as <name>.<lang>.srt (whisper runs twice, unless the speech is English).
    Returns {"srt", "optimized", "original" (or None), "language", "english" (bool), "folder"}.
    """
    video = info.path
    if info.in_cloud:
        from drive_local import make_local
        if on_log:
            on_log(f"Downloading {video.name} from Google Drive …")
        make_local(video, str(info.rel or video.name))
    work = Path(tempfile.mkdtemp(prefix="add_video_"))
    try:
        detected = language if language != "auto" else ""

        def log(line: str):
            nonlocal detected
            m = _LANG_LINE.search(line)
            if m and not detected:
                detected = m.group(1).lower()
            if on_log:
                on_log(line)

        def progress(label):
            return (lambda p: on_progress(label, p)) if on_progress else None

        original = None
        if not translate or keep_original:
            # the spoken language as it is (also tells us which language it is)
            original = tv.transcribe(video, work / "orig", model=model, language=language, translate=False,
                                     max_words=max_words, on_log=log, on_progress=progress("Transcribing"))
        is_english = (detected or language) == "en"
        if not translate or (is_english and original):
            main = original
        else:
            main = tv.transcribe(video, work / "en", model=model, language=language, translate=True,
                                 max_words=max_words, on_log=log, on_progress=progress("Translating to English"))

        out = Path(out_folder) if out_folder else info.out_folder
        out.mkdir(parents=True, exist_ok=True)
        stem = video.stem
        lang = detected or language
        saved = {"language": lang, "english": translate or is_english, "folder": out,
                 "srt": out / f"{stem}.srt", "optimized": out / f"{stem}_optimized.srt", "original": None}
        shutil.copyfile(main["srt"], saved["srt"])
        shutil.copyfile(main["optimized_srt"], saved["optimized"])
        if translate and keep_original and original and not is_english:
            saved["original"] = out / f"{stem}.{lang or 'original'}.srt"
            shutil.copyfile(original["srt"], saved["original"])
        (out / f"{stem}.json").write_text(json.dumps({
            "video": str(info.rel) if info.rel else info.shown, "spoken_language": lang,
            "translated_to_english": bool(saved["english"]), "model": model,
            "transcribed": datetime.now().isoformat(timespec="seconds"),
        }, indent=2))
        return saved
    finally:
        shutil.rmtree(work, ignore_errors=True)


def search_copy(info: VideoInfo, optimized: Path, output_root: Path) -> Path:
    """The copy that search reads: <output>/transcripts/<the video's folder in the input>/<name>_optimized.srt."""
    if info.rel is None:
        raise ValueError("Only videos inside the input folder can be added to search "
                         "(video clips are cut from the input folder).")
    dest = output_root / TRANSCRIPTS / info.rel.parent / f"{info.path.stem}_optimized.srt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if Path(optimized).resolve() != dest.resolve():
        shutil.copyfile(optimized, dest)
    return dest


# ------------------------------------------------------------------ search index
def added_transcripts(output_root: Path) -> dict[str, Path]:
    """Searchable transcripts saved by this tab: path inside the input folder -> file."""
    root = output_root / TRANSCRIPTS
    if not root.is_dir():
        return {}
    return {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*_optimized.srt"))
            if not p.relative_to(root).parts[0] == OTHER}


def combined_zip(output_root: Path, log: Log = print, data_dir: Path = DATA_DIR) -> Path:
    """The newest transcripts zip in data/ plus every transcript added here (added ones win on the same path)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    zips = sorted(data_dir.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    base = zips[0] if zips else None
    entries: dict[str, bytes] = {}
    if base:
        with zipfile.ZipFile(base) as z:
            for name in z.namelist():
                if not name.endswith("/"):
                    entries[name] = z.read(name)
    added = added_transcripts(output_root)
    replaced = 0
    for name, path in added.items():
        # a new transcript replaces any earlier one of the same video (same folder, same video name),
        # e.g. Folder/Name.wav_optimized.srt in the zip <- Folder/Name_optimized.srt added here
        same = [n for n in entries if n != name and video_of(n) == video_of(name)]
        for n in same:
            del entries[n]
        replaced += len(same)
        entries[name] = path.read_bytes()
    out = data_dir / f"{ADDED_ZIP_PREFIX}{datetime.now():%Y%m%d-%H%M%S}.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in entries.items():
            z.writestr(name, data)
    for old in data_dir.glob(f"{ADDED_ZIP_PREFIX}*.zip"):   # only our own earlier combined zips
        if old != out:
            old.unlink(missing_ok=True)
    if log:
        log(f"Transcripts: {len(entries) - len(added)} from {base.name if base else 'no earlier zip'} "
            f"+ {len(added)} added here" + (f" ({replaced} earlier transcript(s) of the same videos replaced)"
                                             if replaced else ""))
    return out


def video_of(zip_name: str) -> str:
    """'Folder/Name.wav_optimized(2).srt' -> 'folder/name': which video a transcript belongs to."""
    from montage import _SRT_SUFFIX
    p = Path(zip_name)
    return f"{p.parent.as_posix()}/{_SRT_SUFFIX.sub('', p.name)}".lower()


def has_base_zip(data_dir: Path = DATA_DIR) -> bool:
    return any(p for p in data_dir.glob("*.zip"))


def update_search(output_root: Path, client=None, embedder=None, log: Log = print,
                  data_dir: Path = DATA_DIR, chunks_dir: Optional[Path] = None) -> dict:
    """Re-chunk everything (seconds) and embed only new or changed chunks. Returns the embedding summary.

    The same cleaning as the full pipeline (run.py): duplicates, whisper loops and credit lines, set-up
    chatter, filler; then sentences, chunks and chunk metadata. data_dir / chunks_dir are for tests.
    """
    # Without an earlier transcripts zip, the rebuilt chunks hold only what was added here: then only add,
    # never remove (an index built elsewhere must not be emptied).
    keep_stale = not has_base_zip(data_dir)
    if keep_stale and log:
        log("No transcripts zip in the data folder: adding only, nothing is removed from the index.")
    zip_path = combined_zip(output_root, log, data_dir)
    if log:
        log("Cleaning and chunking the transcripts …")
    cmd = [sys.executable, str(REPO / "src" / "clean_and_chunk" / "run.py"), "--zip", str(zip_path)]
    if chunks_dir:
        cmd += ["--out", str(chunks_dir)]
    run = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError("Chunking failed:\n" + (run.stderr or run.stdout)[-1500:])
    sys.path.insert(0, str(REPO / "src" / "embeddings"))
    import index_chunks  # noqa: E402
    if log:
        log("Updating the search index …")
    chunks = (Path(chunks_dir) if chunks_dir else REPO / "src" / "clean_and_chunk" / "output") / "chunks.parquet"
    return index_chunks.sync(chunks, client=client, embedder=embedder, log=log, keep_stale=keep_stale)
