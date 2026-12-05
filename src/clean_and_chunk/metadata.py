"""Video-level metadata from folder and file names, plus hand-written overrides (manifest_overrides.csv)."""
from __future__ import annotations

import csv
import fnmatch
import re
from pathlib import PurePosixPath

import config as C

MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
FIELDS = ["video_id", "title", "collection", "role", "speaker", "date", "content_type", "include", "merge_group"]


def fix_typos(s: str) -> str:
    def rep(m):
        w = m.group(0)
        fixed = C.TYPO_FIXES.get(w.lower())
        if not fixed:
            return w
        return fixed.capitalize() if w[0].isupper() else fixed
    return re.sub(r"[A-Za-z]+", rep, s)


def video_key(file_name: str) -> str:
    """'Anna_Thriver.wav_optimized.srt' -> 'Anna_Thriver'."""
    k = re.sub(r"\(\d+\)", "", re.sub(r"^copy of\s+", "", file_name, flags=re.I))
    k = re.sub(r"\.srt$", "", k, flags=re.I)
    k = re.sub(r"_optimized$", "", k, flags=re.I)
    return re.sub(r"\.(wav|mp4|mov|m4a|mp3)$", "", k, flags=re.I)


def parse_date(text: str) -> str | None:
    """20241205 / 2024_11_24 / Nov-2026 / 2026_Oct -> ISO date or year-month. 'Jan20' (no year) -> None."""
    if m := re.search(r"(20\d{2})[_-]?(\d{2})[_-]?(\d{2})", text):
        if 1 <= int(m[2]) <= 12 and 1 <= int(m[3]) <= 31:
            return f"{m[1]}-{m[2]}-{m[3]}"
    if m := re.search(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[-_ ]?(20\d{2})", text, re.I):
        return f"{m[2]}-{MONTHS[m[1].lower()]:02d}"
    if m := re.search(r"(20\d{2})[-_ ](jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", text, re.I):
        return f"{m[1]}-{MONTHS[m[2].lower()]:02d}"
    return None


def collection_of(parts: list[str]) -> str:
    if not parts:
        return "(root)"
    if parts[0].lower() == "partners" and len(parts) > 1:
        return f"Partners/{parts[1]}"
    return parts[0]


def first_match(rules, text: str, default=None):
    for pat, val in rules:
        if re.search(pat, text):
            return val
    return default


def speaker_of(key: str, role: str | None) -> str | None:
    """'Alex_USA_Volunteer' -> 'Alex'; 'Engineer_Family_Survivor' -> None (no person name)."""
    words = [w for w in re.split(r"[_\-\s.]+", key) if w]
    words = [w for w in words if w.lower() not in C.NON_NAME_TOKENS and not re.search(r"\d", w)
             and (role is None or w.lower() != role.lower())]
    return words[0] if words and words[0][:1].isupper() and len(words[0]) > 1 else None


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def derive(path: str) -> dict:
    """Metadata for one file inside the zip, from its folder and file name only."""
    p = PurePosixPath(path)
    parts = [fix_typos(x) for x in p.parent.parts]
    folder = "/".join(parts)
    key = fix_typos(video_key(p.name))
    hay = f"{folder}/{key}".lower()
    ctype = first_match(C.CONTENT_TYPE_RULES, hay, "other")
    role = first_match(C.ROLE_RULES, hay)
    date = parse_date(folder) or parse_date(key)
    speaker = speaker_of(key, role) if ctype == "interview" else None
    coll = collection_of(parts)
    return {
        "source_path": path,
        "folder": folder,
        "file_key": key,
        "video_id": slug(f"{(date or 'nodate').replace('-', '')}_{key}"),
        "title": key.replace("_", " "),
        "collection": coll,
        "role": role,
        "speaker": speaker,
        "date": date,
        "content_type": ctype,
        "include": ctype not in C.EXCLUDE_CONTENT_TYPES,
        "merge_group": None,
    }


# ------------------------------------------------------------------ overrides
def load_overrides() -> list[dict]:
    """Rows of manifest_overrides.csv. `match` is a glob on the path inside the zip (or an exact video_id).
    Empty cells change nothing. Lines starting with # are comments."""
    if not C.OVERRIDES_CSV.exists():
        return []
    with open(C.OVERRIDES_CSV, newline="") as f:
        lines = [l for l in f if l.strip() and not l.lstrip().startswith("#")]
    return [r for r in csv.DictReader(lines) if (r.get("match") or "").strip()]


def apply_overrides(meta: dict, overrides: list[dict]) -> dict:
    for r in overrides:
        pat = r["match"].strip()
        if fnmatch.fnmatch(meta["source_path"], pat) or pat == meta["video_id"]:
            for k in FIELDS:
                v = (r.get(k) or "").strip()
                if not v:
                    continue
                if k == "include":
                    meta[k] = v.lower() in {"1", "true", "yes", "y"}
                else:
                    meta[k] = v
            meta["overridden"] = True
    return meta


def unique_ids(metas: list[dict]) -> None:
    """Make video_id unique by appending the folder's first word, then a counter."""
    seen: dict[str, int] = {}
    for m in metas:
        seen[m["video_id"]] = seen.get(m["video_id"], 0) + 1
    for m in metas:
        if seen[m["video_id"]] > 1:
            m["video_id"] = slug(f"{m['video_id']}_{PurePosixPath(m['folder']).name.split('_')[0]}")
    counts: dict[str, int] = {}
    for m in metas:
        n = counts.get(m["video_id"], 0)
        counts[m["video_id"]] = n + 1
        if n:
            m["video_id"] = f"{m['video_id']}_{n + 1}"
