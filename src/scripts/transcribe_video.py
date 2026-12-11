"""Transcribe one video to SRT with whisper.cpp (the same engine and models as
whisper_output_splitter.py), without the CSV/project-folder setup.

  from transcribe_video import transcribe
  result = transcribe("/path/video.mp4", "out_dir")    # -> {"srt": Path, "optimized_srt": Path}

  python transcribe_video.py /path/video.mp4 -o out_dir [--language auto] [--translate]

Outputs (in out_dir):
  <name>.srt            whisper's subtitles
  <name>_optimized.srt  same text split into short lines (max_words per line), like the main pipeline
The video itself is only read, never changed.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

HERE = Path(__file__).resolve().parent
WHISPER_DIR = HERE / "whisper.cpp"
MODELS_DIR = WHISPER_DIR / "models"
VAD_MODEL = MODELS_DIR / "ggml-silero-v6.2.0.bin"
sys.path.insert(0, str(HERE.parent.parent))
from project_config import setting  # noqa: E402  ([whisper] in config.toml)

DEFAULT_MODEL = setting("whisper", "model", "ggml-large-v3.bin")
DEFAULT_LANGUAGE = setting("whisper", "language", "en")


def whisper_binary() -> Path:
    for candidate in (WHISPER_DIR / "main", WHISPER_DIR / "build" / "bin" / "whisper-cli"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"whisper.cpp is not built in {WHISPER_DIR}. Run ./setup.sh first.")


def available_models() -> list[str]:
    """Whisper models in whisper.cpp/models (test models and the VAD model left out)."""
    return sorted(
        p.name for p in MODELS_DIR.glob("ggml-*.bin")
        if "silero" not in p.name and not p.name.startswith("for-tests")
    )


def extract_audio(video: Path, wav: Path) -> None:
    """16 kHz mono WAV, the format whisper.cpp needs. Works for any audio codec."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
           "-c:a", "pcm_s16le", str(wav)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg could not read the audio from {video.name}:\n{result.stderr.strip()[-800:]}")


def optimize_srt(srt_text: str, max_words: int = 7) -> str:
    """Split long subtitle lines into short ones (same function the main pipeline uses)."""
    import nltk

    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)
    sys.path.insert(0, str(HERE))
    from whisper_output_splitter import split_transcript

    return split_transcript(srt_text, max_words=max_words)


def transcribe(
    video_path,
    out_dir,
    model: str = DEFAULT_MODEL,
    language: str = DEFAULT_LANGUAGE,
    translate: bool = False,
    use_vad: bool = True,
    max_words: int = 7,
    on_progress: Optional[Callable[[int], None]] = None,
    on_log: Optional[Callable[[str], None]] = None,
) -> dict:
    """Video -> SRT. on_progress(percent) and on_log(line) report whisper's progress."""
    video = Path(video_path).expanduser()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video.stem

    wav = out_dir / f"{stem}.wav"
    if on_log:
        on_log(f"Extracting audio from {video.name} ...")
    extract_audio(video, wav)

    model_path = MODELS_DIR / model
    if not model_path.exists():
        raise FileNotFoundError(f"Whisper model not found: {model_path}")
    cmd = [
        str(whisper_binary()), "-m", str(model_path), "-f", str(wav),
        "-l", language, "-osrt", "-of", str(out_dir / stem), "-pp",
        "-t", str(max(1, (os.cpu_count() or 4) - 1)),
    ]
    if translate:
        cmd.append("-tr")
    if use_vad and VAD_MODEL.exists():
        cmd += ["--vad", "-vm", str(VAD_MODEL)]

    if on_log:
        on_log("Running whisper ...")
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: list[str] = []
    for line in process.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-40:]
        match = re.search(r"progress\s*=\s*(\d+)%", line)
        if match and on_progress:
            on_progress(int(match.group(1)))
        elif on_log and line and "progress" not in line:
            on_log(line)
    if process.wait() != 0:
        raise RuntimeError("whisper failed:\n" + "\n".join(tail[-15:]))

    srt = out_dir / f"{stem}.srt"
    if not srt.exists():
        raise RuntimeError("whisper finished but wrote no SRT file:\n" + "\n".join(tail[-15:]))
    wav.unlink(missing_ok=True)

    optimized = out_dir / f"{stem}_optimized.srt"
    text = srt.read_text(encoding="utf-8", errors="replace")
    try:
        optimized.write_text(optimize_srt(text, max_words) if text.strip() else "", encoding="utf-8")
    except ValueError:  # no speech found -> nothing to split
        optimized.write_text(text, encoding="utf-8")
    if on_progress:
        on_progress(100)
    return {"srt": srt, "optimized_srt": optimized}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("-o", "--out", default=".", help="output folder (default: current folder)")
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=available_models() or None)
    ap.add_argument("--language", default=DEFAULT_LANGUAGE, help=f"spoken language, or 'auto' (default: {DEFAULT_LANGUAGE})")
    ap.add_argument("--translate", action="store_true", help="translate to English")
    ap.add_argument("--no-vad", action="store_true", help="don't skip silence with the VAD model")
    ap.add_argument("--max-words", type=int, default=7, help="words per line in the optimized SRT")
    a = ap.parse_args()
    result = transcribe(a.video, a.out, a.model, a.language, a.translate, not a.no_vad, a.max_words,
                        on_progress=lambda p: print(f"\r{p}%", end="", flush=True), on_log=print)
    print(f"\n{result['srt']}\n{result['optimized_srt']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
