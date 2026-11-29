"""Cut moments out of interview videos and join them into one video, with captions burned in.

  from montage import Clip, build_montage
  clips = [Clip(video=Path(".../Olga_Survivor.mp4"), start=812.0, end=870.5, captions=[(812.4, 815.0, "We left at night."), ...])]
  build_montage(clips, "out.mp4")

Only ffmpeg's built-in filters are used (no libass/drawtext), so it works with any ffmpeg build:
captions are drawn as images with Pillow and overlaid. Source videos are only read.

Caption style follows the HyperFrames caption rules: short groups (3-5 words), one on screen
at a time, never starting at exactly 0 s, centred near the bottom inside the title-safe area,
on a dark box so they stay readable over bright footage.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm")
_SRT_SUFFIX = re.compile(r"(\.wav)?(_optimized(\(\d+\))?)?\.srt$", re.I)


@dataclass
class Clip:
    video: Path
    start: float                      # seconds in the source video
    end: float
    captions: list = field(default_factory=list)  # [(start, end, text)] in source-video seconds
    label: str = ""                   # for progress messages


# ------------------------------------------------------------------ finding videos

def find_video_for_srt(srt_path: Path) -> Optional[Path]:
    """The video next to a transcript: Olga_Survivor.wav_optimized.srt -> Olga_Survivor.mp4."""
    folder = srt_path.parent
    stem = _SRT_SUFFIX.sub("", srt_path.name)
    for ext in VIDEO_EXTS:
        for candidate in (folder / f"{stem}{ext}", folder / f"{stem}{ext.upper()}"):
            if candidate.exists():
                return candidate
    if folder.is_dir():
        videos = [p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTS and not p.name.startswith(".")]
        if len(videos) == 1:
            return videos[0]
    return None


# ------------------------------------------------------------------ captions

def caption_groups(sentences: list[tuple[float, float, str]], max_words: int = 4) -> list[tuple[float, float, str]]:
    """Split sentences into short groups; each group's time is proportional to its words."""
    groups = []
    for start, end, text in sentences:
        words = text.split()
        if not words or end <= start:
            continue
        per_word = (end - start) / len(words)
        for i in range(0, len(words), max_words):
            chunk = words[i:i + max_words]
            groups.append((start + i * per_word, start + (i + len(chunk)) * per_word, " ".join(chunk)))
    return groups


def find_font(size: int):
    from PIL import ImageFont

    for path in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",       # macOS
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",                            # Windows
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",    # Linux / Docker
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _wrap(draw, text: str, font, max_width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and draw.textlength(trial, font=font) > max_width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + ([line] if line else [])


def render_caption(text: str, size: tuple[int, int], out: Path) -> None:
    """A transparent full-frame PNG with the caption on a dark box near the bottom."""
    from PIL import Image, ImageDraw

    width, height = size
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    font = find_font(max(18, int(height * 0.055)))
    lines = _wrap(draw, text, font, int(width * 0.8))[:3]
    line_h = int(font.size * 1.25)
    pad_x, pad_y = int(font.size * 0.6), int(font.size * 0.35)
    box_w = int(max(draw.textlength(l, font=font) for l in lines)) + 2 * pad_x
    box_h = line_h * len(lines) + 2 * pad_y
    x0 = (width - box_w) // 2
    y0 = height - int(height * 0.08) - box_h
    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=int(font.size * 0.3), fill=(0, 0, 0, 170))
    for i, line in enumerate(lines):
        line_w = draw.textlength(line, font=font)
        draw.text(((width - line_w) / 2, y0 + pad_y + i * line_h), line, font=font, fill=(255, 255, 255, 255))
    image.save(out)


def _caption_track(groups, clip_start: float, duration: float, size, folder: Path) -> Path:
    """An ffconcat list of PNGs (blank between captions) covering the whole clip."""
    from PIL import Image

    blank = folder / "blank.png"
    Image.new("RGBA", size, (0, 0, 0, 0)).save(blank)
    entries, t = [], 0.0
    for n, (s, e, text) in enumerate(groups):
        s, e = max(s - clip_start, t, 0.15), min(e - clip_start, duration)  # never at exactly 0 s
        if e - s < 0.2:
            continue
        if s > t:
            entries.append((blank, s - t))
        image = folder / f"cap_{n:04d}.png"
        render_caption(text, size, image)
        entries.append((image, e - s))
        t = e
    if duration > t:
        entries.append((blank, duration - t))
    track = folder / "captions.ffconcat"
    lines = ["ffconcat version 1.0"]
    for path, length in entries:
        lines += [f"file '{path.name}'", f"duration {length:.3f}"]
    lines.append(f"file '{entries[-1][0].name}'")  # concat demuxer needs the last file repeated
    track.write_text("\n".join(lines) + "\n")
    return track


# ------------------------------------------------------------------ ffmpeg

def _run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + result.stderr.strip()[-1500:])


def has_audio(video: Path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "json", str(video)],
        capture_output=True, text=True,
    )
    return bool(json.loads(out.stdout or "{}").get("streams"))


# ------------------------------------------------------------------ cutting at pauses
# Transcript times are rounded to whole seconds, so a cut can land up to ~1 s inside a word or
# catch the end of the previous sentence. These move a cut to the nearest pause in the audio.

def find_pauses(video: Path, start: float, end: float, frame_s: float = 0.05) -> list[tuple[float, float]]:
    """Gaps between words between start and end (seconds in the video).

    Loudness is measured every 50 ms; a gap is a run of frames at least 12 dB quieter than the
    speech around it, so it works for quiet rooms and for noisy ones (where pauses are only dips).
    """
    start = max(0.0, start)
    samples = int(16000 * frame_s)
    run = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(video),
         "-vn", "-ac", "1", "-af", f"aresample=16000,asetnsamples={samples},"
         "astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level",
         "-f", "null", "-"], capture_output=True, text=True)
    times = [float(x) for x in re.findall(r"pts_time:([\d.]+)", run.stderr)]
    levels = [float(x) if x not in ("-inf", "inf") else -120.0
              for x in re.findall(r"RMS_level=(-?[\d.]+|-?inf)", run.stderr)]
    if not levels:
        return []
    loud = sorted(levels)[len(levels) // 2]                 # typical speech level here
    quiet = min(loud - 12.0, -30.0) if loud > -30 else loud - 6.0
    pauses, run_start = [], None
    for t, level in zip(times, levels):
        if level <= quiet and run_start is None:
            run_start = t
        elif level > quiet and run_start is not None:
            pauses.append((start + run_start, start + t))
            run_start = None
    if run_start is not None:
        pauses.append((start + run_start, start + times[-1] + frame_s))
    return pauses


def snap_start(video: Path, t: float, window: float = 1.2) -> float:
    """Start just before speech begins: the end of the pause nearest t."""
    pauses = [p for p in find_pauses(video, t - window, t + window) if p[1] <= t + 0.6]
    if not pauses:
        return t
    a, b = min(pauses, key=lambda p: abs(p[1] - t))
    return round(max(a, b - 0.15, 0.0), 3)


def snap_end(video: Path, t: float, window: float = 1.2) -> float:
    """End just after speech stops: the start of the pause nearest t."""
    pauses = [p for p in find_pauses(video, t - window, t + window) if p[0] >= t - 0.6]
    if not pauses:
        return t
    a, b = min(pauses, key=lambda p: abs(p[0] - t))
    return round(min(b, a + 0.2), 3)


def snap_clip(clip: Clip) -> Clip:
    """The same clip with both cuts moved to the nearest pause (if there is one within ~1 s)."""
    start, end = snap_start(clip.video, clip.start), snap_end(clip.video, clip.end)
    if end - start < 0.5:
        return clip
    return Clip(clip.video, start, end, clip.captions, clip.label)


def render_clip(clip: Clip, out: Path, size=(1280, 720), fps: int = 30,
                captions: bool = True, words_per_caption: int = 4) -> Path:
    """One clip: cut, scale/pad to `size`, captions overlaid, audio normalised (AAC 48 kHz stereo)."""
    if not clip.video.exists():
        raise FileNotFoundError(f"Video not found: {clip.video}")
    duration = clip.end - clip.start
    if duration <= 0.2:
        raise ValueError(f"Clip end must be after start ({clip.label or clip.video.name})")
    width, height = size
    work = Path(tempfile.mkdtemp(prefix="clip_", dir=out.parent))
    try:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{clip.start:.3f}", "-t", f"{duration:.3f}", "-i", str(clip.video)]
        base = (f"[0:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps={fps},format=yuv420p")
        groups = caption_groups(clip.captions, words_per_caption) if captions else []
        inputs = 1
        if groups:
            track = _caption_track(groups, clip.start, duration, size, work)
            cmd += ["-f", "concat", "-safe", "0", "-i", str(track)]
            graph = f"{base}[base];[1:v]format=rgba[cap];[base][cap]overlay=0:0:eof_action=pass,format=yuv420p[v]"
            inputs += 1
        else:
            graph = f"{base}[v]"
        if has_audio(clip.video):
            audio = "0:a:0"
        else:  # silent source: add silence so every clip joins cleanly
            cmd += ["-f", "lavfi", "-t", f"{duration:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
            audio = f"{inputs}:a"
        cmd += ["-filter_complex", graph, "-map", "[v]", "-map", audio,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
                "-t", f"{duration:.3f}", "-movflags", "+faststart", str(out)]
        _run(cmd)
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build_montage(
    clips: list[Clip],
    out_path,
    size=(1280, 720),
    captions: bool = True,
    words_per_caption: int = 4,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
    snap_to_pauses: bool = True,
    keep_parts: Optional[list] = None,
) -> Path:
    """Render every clip, then join them in order into one MP4.

    snap_to_pauses: move each cut to the nearest pause in the speech, so clips don't start or end mid-word.
    keep_parts: a list of file paths, one per clip; each rendered clip is also saved there (same encoding
    as in the joined video).
    """
    if keep_parts is not None and len(keep_parts) != len(clips):
        raise ValueError("keep_parts needs one path per clip")
    if not clips:
        raise ValueError("No clips to join")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="montage_", dir=out_path.parent))
    try:
        parts = []
        for i, clip in enumerate(clips):
            if on_progress:
                on_progress(i, len(clips), clip.label or clip.video.name)
            if snap_to_pauses:
                clip = snap_clip(clip)
            parts.append(render_clip(clip, work / f"part_{i:03d}.mp4", size, captions=captions,
                                     words_per_caption=words_per_caption))
        if on_progress:
            on_progress(len(clips), len(clips), "Joining clips")
        listing = work / "parts.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in parts))
        _run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
              "-c", "copy", "-movflags", "+faststart", str(out_path)])
        for part, target in zip(parts, keep_parts or []):
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(part), "-c", "copy",
                  "-movflags", "+faststart", str(target)])
        return out_path
    finally:
        shutil.rmtree(work, ignore_errors=True)
