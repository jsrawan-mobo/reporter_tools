"""One video per central point, with its subtitles and audio (Jerry's folder layout).

For the included rows of one central point (from central_points.find_central_points), best first:
the answers, with the interviewer's question shown once at the start (question="once", default),
never ("none"), or before every answer ("each"). Writes into <out_root>/<point>/:

    <point>.mp4              all the clips joined
    clips/                   the same clips as separate files: "01 <speaker>.mp4", "01 <speaker> (question).mp4", ...
    <point>.srt              what is said, timed to the video (the transcript: whisper's rough translation)
    <point>_highlights.srt   one line per answer: "<speaker>: <the line that makes the point>"
    <point>.mp3              the audio
    clips.csv                the clips, with where each one sits in the video (film_start / film_end)

Everything is made in a temporary folder and moved into place at the end, so Google Drive never
syncs half-written files. Source videos are only read.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from central_points import CSV_COLUMNS, DRIVE_PREFIX, folder_name
from montage import Clip, build_montage, caption_groups, snap_clip

FPS = 30
QUESTION_MODES = ("once", "none", "each")


def _safe(text: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "-", str(text)).strip() or "clip"


def video_on_disk(drive_path: str, content_root: Path) -> Optional[Path]:
    """'HFundsMarketing/content/x/y.mp4' -> <content_root>/x/y.mp4"""
    if not isinstance(drive_path, str) or not drive_path.startswith(DRIVE_PREFIX + "/"):
        return None
    return Path(content_root) / drive_path[len(DRIVE_PREFIX) + 1:]


def captions_from_sentences(sentences: pd.DataFrame, source_file: str, start: float, end: float) -> list:
    """[(start, end, text)] in video seconds for the transcript sentences spoken between start and end."""
    s = sentences[sentences["source_file"] == source_file]
    if "is_filler" in s:
        s = s[~s["is_filler"].fillna(False).astype(bool)]
    begin = s["source_start"]
    finish = begin + (s["end"] - s["start"])
    s = s[(finish > start) & (begin < end)]
    return [(float(b), float(b + (e - a)), t) for b, a, e, t in zip(s["source_start"], s["start"], s["end"], s["text"])]


def point_rows(df: pd.DataFrame, point: str) -> pd.DataFrame:
    """The included rows of one point, best first."""
    rows = df[(df["central_point"] == point) & df["include"].eq("yes")]
    return rows.sort_values("score", ascending=False).reset_index(drop=True)


def _srt_time(t: float) -> str:
    ms = int(round(max(t, 0.0) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_srt(entries: list[tuple[float, float, str]], path: Path) -> None:
    lines = []
    for n, (start, end, text) in enumerate(sorted(entries), 1):
        lines += [str(n), f"{_srt_time(start)} --> {_srt_time(end)}", text.strip(), ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def _frames(seconds: float) -> float:
    """Clip lengths in the joined video are whole frames."""
    return round(seconds * FPS) / FPS


def build_point_video(
    rows: pd.DataFrame,
    point: str,
    out_root: Path,
    content_root: Path,
    captions_for: Callable[[str, float, float], list],
    size=(1280, 720),
    burn_captions: bool = True,
    snap_to_pauses: bool = True,
    words_per_line: int = 7,
    question: str = "once",
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> dict[str, Path]:
    """Make the folder for one central point. Returns {"video", "srt", "highlights", "mp3", "csv"} paths.

    rows: point_rows(...) of the master table. captions_for(source_file, start, end) -> [(start, end, text)]
    in video seconds (the transcript sentences). Videos must already be on this computer.
    question: "once" = only the first answer is preceded by its question; "none" = answers only;
    "each" = every answer is preceded by its question.
    """
    if question not in QUESTION_MODES:
        raise ValueError(f"question must be one of {QUESTION_MODES}")
    if rows.empty:
        raise ValueError(f"No included clips for “{point}”.")
    name = folder_name(point)

    # 1) the clips: the answer for each row, its question before it (see `question`; one clip when they touch)
    clips, owners, kinds = [], [], []   # owners: row index per clip; kinds: "answer" / "question"
    for i, r in rows.iterrows():
        video = video_on_disk(r["video_drive_path"], content_root)
        if video is None or not video.exists():
            continue
        source = str(r["transcript_drive_path"])[len(DRIVE_PREFIX) + 1:]
        spans = []
        ask = question == "each" or (question == "once" and not clips)
        if ask and r["q_end_s"] - r["q_start_s"] > 0.3:
            spans.append((r["q_start_s"], r["q_end_s"], "question"))
        if spans and abs(spans[-1][1] - r["a_start_s"]) < 0.6:
            spans[-1] = (spans[-1][0], r["a_end_s"], "answer")
        else:
            spans.append((r["a_start_s"], r["a_end_s"], "answer"))
        for s, e, kind in spans:
            clip = Clip(video, float(s), float(e), captions_for(source, float(s), float(e)),
                        label=f"{r['speaker']} {int(s) // 60}:{int(s) % 60:02d}")
            if snap_to_pauses:
                clip = snap_clip(clip)
            clips.append(clip)
            owners.append(i)
            kinds.append(kind)
    if not clips:
        raise ValueError("None of the videos for this point were found next to their transcripts.")

    work = Path(tempfile.mkdtemp(prefix="point_video_"))
    try:
        video_out = work / f"{name}.mp4"
        order = {o: n for n, o in enumerate(dict.fromkeys(owners), 1)}
        width = max(2, len(str(len(order))))
        part_names = [f"{order[o]:0{width}d} {_safe(rows.at[o, 'speaker'])}"
                      + (" (question)" if k == "question" else "") + ".mp4" for o, k in zip(owners, kinds)]
        clips_dir = work / "clips"
        build_montage(clips, video_out, size=size, captions=burn_captions, words_per_caption=4,
                      on_progress=on_progress, snap_to_pauses=False,   # already snapped above
                      keep_parts=[clips_dir / n for n in part_names])

        # 2) where each clip sits in the joined video
        film, t = [], 0.0
        for clip in clips:
            d = _frames(clip.end - clip.start)
            film.append((t, t + d))
            t += d

        # 3) transcript SRT and "Name: point" SRT, timed to the joined video
        transcript, highlights = [], []
        for clip, (f0, f1) in zip(clips, film):
            for s, e, text in caption_groups(clip.captions, words_per_line):
                a, b = max(s, clip.start), min(e, clip.end)
                if b - a > 0.2:
                    transcript.append((f0 + a - clip.start, f0 + b - clip.start, text))
        rows = rows.copy()
        rows["film_start"], rows["film_end"] = "", ""
        for i in dict.fromkeys(owners):
            spans = [film[n] for n, o in enumerate(owners) if o == i]
            start, end = spans[0][0], spans[-1][1]
            highlights.append((start + 0.15, end, str(rows.at[i, "highlight"])))
            rows.at[i, "film_start"] = _srt_time(start)[:8]
            rows.at[i, "film_end"] = _srt_time(end)[:8]
        srt_out, hl_out = work / f"{name}.srt", work / f"{name}_highlights.srt"
        write_srt(transcript, srt_out)
        write_srt(highlights, hl_out)

        # 4) the audio as MP3
        mp3_out = work / f"{name}.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_out), "-vn",
                        "-af", "aresample=async=1:first_pts=0", "-c:a", "libmp3lame", "-q:a", "2", str(mp3_out)], check=True)

        # 5) the clip list, with positions in the video
        used = rows.loc[list(dict.fromkeys(owners))].copy()
        used["order"] = range(1, len(used) + 1)
        used["clip_files"] = ["; ".join(f"clips/{n}" for n, o in zip(part_names, owners) if o == i)
                              for i in used.index]
        csv_out = work / "clips.csv"
        cols = ["order", "film_start", "film_end", "clip_files"] + [c for c in CSV_COLUMNS if c not in ("order",) and c in used]
        used[cols].to_csv(csv_out, index=False)

        # 6) move everything into the point's folder
        dest = Path(out_root) / name
        dest.mkdir(parents=True, exist_ok=True)
        result = {}
        for key, f in [("video", video_out), ("srt", srt_out), ("highlights", hl_out), ("mp3", mp3_out),
                       ("csv", csv_out)]:
            target = dest / f.name
            shutil.move(str(f), target)
            result[key] = target
        old = dest / "clips"            # replace the previous run's clips (only files this script made)
        if old.is_dir():
            shutil.rmtree(old)
        shutil.move(str(clips_dir), old)
        result["clips"] = old
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)
