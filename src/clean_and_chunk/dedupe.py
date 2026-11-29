"""Find duplicate transcripts: exact copies (same bytes) and near copies (one contained in another)."""
from __future__ import annotations

import re

import config as C


def shingles(text: str, n: int = 6) -> set[str]:
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def copy_penalty(path: str) -> int:
    return sum(bool(re.search(p, path, re.I)) for p in C.COPY_MARKERS)


def find_duplicates(items: list[dict]) -> dict[str, tuple[str, str]]:
    """items: dicts with source_path, sha, text, duration, date.
    -> {source_path_to_drop: (kept_source_path, reason)}

    Order of preference for the copy that is kept: bigger text, fewer copy markers ("temp", " 2", "(1)"),
    has a date, then alphabetical path.
    """
    for it in items:
        it["_sh"] = shingles(it["text"])
    order = sorted(items, key=lambda r: (-len(r["_sh"]), copy_penalty(r["source_path"]),
                                         r.get("date") is None, r["source_path"]))
    keep: list[dict] = []
    dropped: dict[str, tuple[str, str]] = {}
    for r in order:
        dup = None
        for k in keep:
            if r["sha"] == k["sha"]:
                dup = (k["source_path"], "exact copy")
                break
            if not r["_sh"]:
                continue
            ov = len(r["_sh"] & k["_sh"]) / max(1, min(len(r["_sh"]), len(k["_sh"])))
            same_len = abs(r["duration"] - k["duration"]) <= 0.02 * max(r["duration"], k["duration"], 1)
            if ov >= C.DUPLICATE_CONTAINMENT:
                dup = (k["source_path"], f"{ov:.0%} contained in bigger file")
                break
            if ov >= C.DUPLICATE_SAME_LENGTH_OVERLAP and same_len:
                dup = (k["source_path"], f"same length, {ov:.0%} shared text")
                break
        if dup:
            dropped[r["source_path"]] = dup
        else:
            keep.append(r)
    for it in items:
        it.pop("_sh", None)
    return dropped
