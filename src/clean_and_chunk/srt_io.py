"""Find the input zip, read the transcripts inside it, parse SRT text into cues."""
from __future__ import annotations

import hashlib
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import config as C

TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


@dataclass
class Cue:
    start: float
    end: float
    text: str
    src: str = ""                     # source file (path inside the zip)
    src_start: float = 0.0            # start time inside that source file (differs after clips are merged)
    flags: set = field(default_factory=set)


@dataclass
class SrtFile:
    path: str                         # path inside the zip
    sha: str
    text: str


def find_zip(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"zip not found: {p}")
        return p
    zips = sorted(C.DATA_DIR.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not zips:
        raise SystemExit(f"no .zip in {C.DATA_DIR} - put the transcripts zip there")
    return zips[0]


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_zip(zip_path: Path) -> list[SrtFile]:
    """Every transcript in the zip (macOS junk and non-matching files skipped)."""
    pat = re.compile(C.SRT_PATTERN, re.I)
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            base = name.rsplit("/", 1)[-1]
            if info.is_dir() or "__MACOSX" in name or base.startswith("._") or not pat.search(base):
                continue
            data = z.read(info)
            text = data.decode("utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
            out.append(SrtFile(path=name, sha=hashlib.sha256(data).hexdigest(), text=text))
    return sorted(out, key=lambda f: f.path)


def _secs(h, m, s, frac) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(frac) / 10 ** len(frac)


def parse_srt(text: str, src: str = "") -> list[Cue]:
    """SRT text -> cues. Tolerates missing index lines, extra blank lines, and '.' instead of ','."""
    cues = []
    for block in re.split(r"\n\s*\n", text):
        lines = [l for l in block.split("\n") if l.strip()]
        for i, line in enumerate(lines):
            m = TIME.search(line)
            if m:
                body = " ".join(l.strip() for l in lines[i + 1:])
                g = m.groups()
                s, e = _secs(*g[:4]), _secs(*g[4:])
                cues.append(Cue(s, e, body, src=src, src_start=s))
                break
    return cues
