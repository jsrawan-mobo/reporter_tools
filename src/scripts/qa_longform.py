"""Long-form Q&A videos for YouTube: one video per interview, raw cuts of the interviewer's questions and
the full answers, with every pause longer than 10 s taken out and captions drawn on the video.

How the cuts are chosen: the video starts at the interviewer's on-camera introduction ("Hi, my name is
Jag ...", so rehearsals before it are dropped; if there is none, at the first question) and ends with the
last answer. Off-camera talk in between ("one second", "let's start again", "I will stop the video", "is it
recording?") is cut out, which splits the interview into blocks. Inside a block, any silence of 10 s or
more is cut down to 1 s. Captions name who speaks: "Jag: ..." for the questions, "<interviewee>: ..." for
the answers (the transcripts don't say who speaks, so this follows the detected question/answer times).

    poetry run python src/scripts/qa_longform.py list                      # interviews in scope + their blocks
    poetry run python src/scripts/qa_longform.py plan  Tanya_Mom           # write cuts.csv only (to review)
    poetry run python src/scripts/qa_longform.py build Tanya_Mom           # make the video (plans first if needed)
    poetry run python src/scripts/qa_longform.py build --all               # every interview in scope; resumable
    poetry run python src/scripts/qa_longform.py build Tanya_Mom --force   # rebuild (e.g. after editing cuts.csv)
    poetry run python src/scripts/qa_longform.py chapters Tanya_Mom        # re-split after editing chapters.txt

Writes <qa_dir>/<collection>/<interview folder>/:
    <name> - Long form.mp4   the whole video (1920x1080, captions drawn on)
    <name> - Long form.srt   the captions with speaker names, timed to the video
    <name> - Long form.mp3   the audio
    chapters/             every chapter of the long form as its own video: "01 Introduction.mp4", "02 How did
                          you come here.mp4", ... (cut at the times in chapters.txt)
    cuts.csv              the blocks: include yes/no, start/end in the source video, where each sits in the
                          video, seconds of pauses removed. Edit include/start_s/end_s and build --force.
    chapters.txt          YouTube chapters (paste into the description): one per detected question.
                          A draft: questions the detector missed have no chapter, so check it before posting.
Source videos are only read; cloud-only ones are downloaded by Drive first.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]

import re  # noqa: E402

import pandas as pd  # noqa: E402

import qa_pairs  # noqa: E402
from central_points import OUTPUT  # noqa: E402
from drive_local import human, make_local, online_only  # noqa: E402
from montage import Clip, build_montage, find_pauses, find_video_for_srt, snap_end, snap_start  # noqa: E402
from point_video import _frames, _srt_time, captions_from_sentences, write_srt  # noqa: E402
from project_config import content_dir, qa_dir, setting  # noqa: E402

COLLECTIONS = ("HearOurStories", "Diapers")
INTERVIEWER = setting("qa_longform", "interviewer", "Jag")
MIN_BLOCK_S = 5.0        # shorter pieces between two chatter cuts are dropped
INTRO = re.compile(r"\bmy name is\b|\blet'?s (start|begin)\b|\bwe'?re ready\b|\bready to start\b", re.I)
CHATTER = re.compile(
    r"\b(one second|one moment|give me (a|one) (second|minute|moment)|one and a half second|"
    r"(i will|i'll|i'm going to|we'll|let me) stop( the video| recording| that)?\b|stop the video|"
    r"start again|let'?s start|can you record|is it recording|it'?s recording|we'?re ready|ready to start|"
    r"let me set|set the video|nanny|let'?s skip|back to the questions|repeat everything|"
    r"i'?m gonna put this|do a second recording)", re.I)
_SENTENCES = None
LONG_PAUSE_S = 10.0      # silences at least this long are cut ...
KEEP_PAUSE_S = 1.0       # ... down to this


def log(msg: str) -> None:
    print(msg, flush=True)


def interviews(collections=COLLECTIONS) -> dict[str, pd.DataFrame]:
    """{name: its Q&A pairs} for every interview in scope (name = the video file's stem)."""
    pairs = qa_pairs.load_pairs()
    pairs = pairs[pairs["collection"].isin(collections)]
    out = {}
    for src, rows in pairs.groupby("source_file"):
        video = find_video_for_srt(content_dir() / src)
        name = video.stem if video else Path(src).name.split(".")[0]
        out[name] = rows.sort_values("q_start").reset_index(drop=True)
    return dict(sorted(out.items()))


def folder_for(rows: pd.DataFrame) -> Path:
    src = Path(rows["source_file"].iloc[0])
    return qa_dir() / src.parent


def _sentences() -> pd.DataFrame:
    global _SENTENCES
    if _SENTENCES is None:
        _SENTENCES = pd.read_parquet(OUTPUT / "sentences.parquet")
    return _SENTENCES


def plan(rows: pd.DataFrame) -> pd.DataFrame:
    """The blocks of one interview: intro -> last answer, minus off-camera chatter. One row per block."""
    S = _sentences()
    s = S[S["source_file"] == rows["source_file"].iloc[0]].sort_values("source_start")
    if "is_filler" in s:
        s = s[~s["is_filler"].fillna(False).astype(bool)]
    starts = s["source_start"].tolist()
    ends = [b + (e - a) for b, a, e in zip(s["source_start"], s["start"], s["end"])]
    texts = s["text"].tolist()
    end_all = float(rows["a_end"].max())
    first_q = float(rows["q_start"].min())
    # start: the last on-camera intro in the first 40 % of the interview, else the first question
    limit = first_q + 0.4 * (end_all - first_q)
    named = re.compile(rf"\b(my name is|i'?m|i am) {re.escape(INTERVIEWER)}\b|\bmy name is\b", re.I)
    intros = [t for t, x in zip(starts, texts) if t <= limit and named.search(x)] or \
             [t for t, x in zip(starts, texts) if t <= limit and INTRO.search(x)]
    start = intros[-1] if intros else first_q
    if intros and not any(t == start and named.search(x) for t, x in zip(starts, texts)):
        # "let's start" itself is chatter: begin with the sentence after it
        nxt = [t for t in starts if t > start]
        start = nxt[0] if nxt else start
    # cut out chatter sentences between start and end
    blocks, cur = [], start
    for i, (t, x) in enumerate(zip(starts, texts)):
        if t < start or t >= end_all:
            continue
        if CHATTER.search(x) and not x.lower().startswith(("hi", "hello")):
            nxt = starts[i + 1] if i + 1 < len(starts) else ends[i]
            if t - cur >= MIN_BLOCK_S:
                blocks.append((cur, t))
            cur = max(cur, nxt)
    if end_all - cur >= MIN_BLOCK_S:
        blocks.append((cur, end_all))
    out = []
    for n, (a, b) in enumerate(blocks, 1):
        inside = [x for t, x in zip(starts, texts) if a <= t < b]
        out.append({"block": n, "include": "yes", "start_s": round(a, 2), "end_s": round(b, 2),
                    "length": _srt_time(b - a)[:8], "words": sum(len(x.split()) for x in inside),
                    "starts_with": (inside[0] if inside else "")[:100],
                    "ends_with": (inside[-1] if inside else "")[-100:]})
    return pd.DataFrame(out)


def drop_long_pauses(video: Path, start: float, end: float) -> tuple[list[tuple[float, float]], float]:
    """(spans to keep, seconds removed): [start, end] minus every silence >= LONG_PAUSE_S (kept as 1 s)."""
    keep, cursor, removed = [], start, 0.0
    for a, b in find_pauses(video, start, end):
        if b - a >= LONG_PAUSE_S:
            cut_from, cut_to = a + KEEP_PAUSE_S / 2, b - KEEP_PAUSE_S / 2
            if cut_from - cursor > 0.3:
                keep.append((cursor, cut_from))
            removed += cut_to - cut_from
            cursor = cut_to
    if end - cursor > 0.3:
        keep.append((cursor, end))
    return keep, removed


def labelled_captions(sentences: pd.DataFrame, rows: pd.DataFrame, speaker: str, s: float, e: float) -> list:
    """Transcript captions between s and e; the first line of each question / answer names the speaker."""
    caps = captions_from_sentences(sentences, rows["source_file"].iloc[0], s, e)
    labels = {}
    for _, r in rows.iterrows():
        q = [c for c in caps if r["q_start"] - 0.5 <= c[0] < r["q_end"]]
        a = [c for c in caps if r["a_start"] - 0.5 <= c[0] < r["a_end"]]
        if q:
            labels.setdefault(q[0][0], INTERVIEWER)
        if a:
            labels.setdefault(a[0][0], speaker)
    intro = re.compile(rf"\b(my name is|i'?m|i am) {re.escape(INTERVIEWER)}\b", re.I)
    for b, _, t in caps:
        if intro.search(t):
            labels[b] = INTERVIEWER
    return [(b, f, f"{labels[b]}: {t}" if b in labels else t) for b, f, t in caps]


SUFFIX = "Long form"


def _safe(text: str, n: int = 60) -> str:
    text = re.sub(r'[\\/:*?"<>|]+', "", str(text)).strip().rstrip(".?!")
    return (text[:n].rsplit(" ", 1)[0] if len(text) > n else text) or "chapter"


def split_chapters(dest: Path, name: str) -> Path:
    """Cut <name> - Long form.mp4 into chapters/NN <title>.mp4 at the times in chapters.txt."""
    video = dest / f"{name} - {SUFFIX}.mp4"
    def secs(hms: str) -> float:
        return sum(float(x) * m for x, m in zip(hms.split(":"), (3600, 60, 1)))

    marks = []
    for line in (dest / "chapters.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            t, _, title = line.strip().partition(" ")
            marks.append((secs(t), title or "chapter"))
    total = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                  str(video)], capture_output=True, text=True).stdout.strip())
    work = Path(tempfile.mkdtemp(prefix="qa_chapters_"))
    try:
        out = work / "chapters"
        out.mkdir()
        width = max(2, len(str(len(marks))))
        for n, (start, title) in enumerate(marks):
            end = marks[n + 1][0] if n + 1 < len(marks) else total
            if end - start < 1:
                continue
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(video),
                            "-t", f"{end - start:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
                            str(out / f"{n + 1:0{width}d} {_safe(title)}.mp4")], check=True)
        old = dest / "chapters"
        if old.is_dir():
            shutil.rmtree(old)               # only files this script made
        shutil.move(str(out), old)
        log(f"  {len(list(old.glob('*.mp4')))} chapter files -> {old}")
        return old
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build(name: str, rows: pd.DataFrame, force: bool = False, size=(1920, 1080)) -> Path | None:
    dest = folder_for(rows)
    video_out = dest / f"{name} - {SUFFIX}.mp4"
    old = dest / f"{name} - Q&A.mp4"             # earlier name: rename instead of rebuilding
    if old.exists() and not video_out.exists() and not force:
        for ext in (".mp4", ".srt", ".mp3"):
            f = dest / f"{name} - Q&A{ext}"
            if f.exists():
                f.rename(dest / f"{name} - {SUFFIX}{ext}")
        log(f"  renamed to {video_out.name}")
    if video_out.exists() and not force:
        if not (dest / "chapters").is_dir():
            split_chapters(dest, name)
        else:
            log(f"  already made: {video_out}  (--force to redo)")
        return video_out
    root = content_dir()
    video = find_video_for_srt(root / rows["source_file"].iloc[0])
    if video is None:
        raise FileNotFoundError(f"No video next to {rows['source_file'].iloc[0]}")
    if online_only(video):
        log(f"  downloading {video.relative_to(root)} ({human(video.stat().st_size)}) ...")
        last = [-1]

        def progress(done: int, total: int) -> None:
            pct = int(100 * done / total) if total else 0
            if pct // 20 != last[0]:
                last[0] = pct // 20
                log(f"    {human(done)} / {human(total)} ({pct}%)")
        make_local(video, str(video.relative_to(root)), on_progress=progress, poll_s=5.0)

    dest.mkdir(parents=True, exist_ok=True)
    cuts_file = dest / "cuts.csv"
    cuts = pd.read_csv(cuts_file, keep_default_na=False) if cuts_file.exists() else plan(rows)
    speaker = str(rows["speaker"].iloc[0])
    sentences = _sentences()

    clips, owner = [], []
    cuts["pauses_removed_s"] = 0.0
    for i, c in cuts.iterrows():
        if str(c["include"]).strip().lower() != "yes":
            continue
        s, e = snap_start(video, float(c["start_s"])), snap_end(video, float(c["end_s"]))
        spans, removed = drop_long_pauses(video, s, e)
        cuts.at[i, "pauses_removed_s"] = round(removed, 1)
        for a, b in spans:
            clips.append(Clip(video, a, b, labelled_captions(sentences, rows, speaker, a, b),
                              label=f"block {c['block']} {int(a) // 60}:{int(a) % 60:02d}"))
            owner.append(i)
    if not clips:
        raise ValueError("No blocks included in cuts.csv")
    log(f"  {int(cuts['include'].astype(str).str.lower().eq('yes').sum())} blocks -> {len(clips)} cuts "
        f"({cuts['pauses_removed_s'].sum():.0f} s of long pauses removed)")

    work = Path(tempfile.mkdtemp(prefix="qa_longform_"))
    try:
        tmp_video = work / video_out.name
        build_montage(clips, tmp_video, size=size, captions=True, words_per_caption=6, snap_to_pauses=False,
                      on_progress=lambda d, n, lab: log(f"  cutting {d}/{n} {lab}") if d % 5 == 0 or d == n else None)

        # where each cut sits in the video -> SRT, chapters, block positions
        film, t = [], 0.0
        for clip in clips:
            d = _frames(clip.end - clip.start)
            film.append((t, t + d))
            t += d

        def to_film(x: float) -> float | None:
            for clip, (f0, _) in zip(clips, film):
                if clip.start - 0.01 <= x <= clip.end + 0.01:
                    return f0 + x - clip.start
            return None

        srt = []
        for clip, (f0, _) in zip(clips, film):
            for s, e, text in clip.captions:
                a, b = max(s, clip.start), min(e, clip.end)
                if b - a > 0.2:
                    srt.append((f0 + a - clip.start, f0 + b - clip.start, text))
        write_srt(srt, work / f"{name} - {SUFFIX}.srt")

        chapters = []
        for _, r in rows[rows["question"].str.contains(r"\?", regex=True)].iterrows():
            ft = to_film(float(r["q_start"]))
            if ft is None:
                ft = to_film(float(r["q_start"]) + 1.0)
            if ft is not None and (not chapters or ft - chapters[-1][0] >= 10):
                chapters.append((ft, " ".join(str(r["question"]).split()[:12])))
        if not chapters or chapters[0][0] >= 10:
            chapters.insert(0, (0.0, "Introduction"))
        else:
            chapters[0] = (0.0, chapters[0][1])
        (work / "chapters.txt").write_text(
            "".join(f"{_srt_time(ft)[:8]} {q}\n" for ft, q in chapters), encoding="utf-8")

        cuts["film_start"], cuts["film_end"] = "", ""
        for i in dict.fromkeys(owner):
            spans = [film[n] for n, o in enumerate(owner) if o == i]
            cuts.at[i, "film_start"] = _srt_time(spans[0][0])[:8]
            cuts.at[i, "film_end"] = _srt_time(spans[-1][1])[:8]
        cuts["source_video"] = str(video.relative_to(root))
        cuts.to_csv(work / "cuts.csv", index=False)

        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_video), "-vn",
                        "-af", "aresample=async=1:first_pts=0", "-c:a", "libmp3lame", "-q:a", "2",
                        str(work / f"{name} - {SUFFIX}.mp3")], check=True)
        for f in work.iterdir():
            shutil.move(str(f), dest / f.name)
        for ext in (".mp4", ".srt", ".mp3"):           # an earlier version's files
            (dest / f"{name} - Q&A{ext}").unlink(missing_ok=True)
        log(f"  saved {dest}  ({_srt_time(t)[:8]} long, {len(chapters)} chapters)")
        split_chapters(dest, name)
        return video_out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["list", "plan", "build", "chapters"])
    ap.add_argument("names", nargs="*", help="interview names (see list), e.g. Tanya_Mom")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true", help="rebuild videos that exist / replan cuts.csv")
    args = ap.parse_args()

    found = interviews()
    if args.action == "list":
        for name, rows in found.items():
            p = plan(rows)
            done = (folder_for(rows) / f"{name} - {SUFFIX}.mp4").exists()
            log(f"{'video' if done else '     '}  {name:38} {rows['collection'].iloc[0]:15} "
                f"{len(p)} blocks, {_srt_time(sum(p['end_s'] - p['start_s']))[:8]}")
        return 0
    names = list(found) if args.all else args.names
    unknown = [n for n in names if n not in found]
    if unknown or not names:
        log(f"Unknown interview(s): {unknown}. Run `list` to see the names." if unknown else "Name an interview or --all")
        return 1
    failed = []
    for name in names:
        rows = found[name]
        log(f"=== {name}")
        try:
            if args.action == "chapters":
                split_chapters(folder_for(rows), name)
            elif args.action == "plan":
                f = folder_for(rows) / "cuts.csv"
                if f.exists() and not args.force:
                    log(f"  exists (--force to replace): {f}")
                    continue
                f.parent.mkdir(parents=True, exist_ok=True)
                plan(rows).to_csv(f, index=False)
                log(f"  wrote {f}")
            else:
                build(name, rows, force=args.force)
        except Exception as exc:  # noqa: BLE001
            log(f"  FAILED: {exc}")
            failed.append(name)
    if failed:
        log(f"{len(failed)} failed: {', '.join(failed)}. Run the same command again to retry.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
