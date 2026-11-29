"""Cue-level cleaning: timing, text fixes, hallucination loops, set-up chatter, language flags.

Each function takes a list of Cue and returns (new list, number of changes) so the run report can show
exactly what changed in every file.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

import config as C
from srt_io import Cue

CYR = re.compile(r"[Ѐ-ӿ]")
HALLU = [re.compile(p, re.I) for p in C.HALLUCINATION_PATTERNS]
SETUP = [re.compile(p, re.I) for p in C.SETUP_PATTERNS]


def norm(text: str) -> str:
    """Comparison form: lower-case words only."""
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.lower()))


# ------------------------------------------------------------------ text
def fix_text(t: str) -> tuple[str, set]:
    """Normalise one cue's text. Returns (text, flags)."""
    flags = set()
    t = unicodedata.normalize("NFC", t)
    t = re.sub(r"<[^>]+>|\{\\[^}]*\}", "", t)                 # <i>, {\an8}
    if "♪" in t or "♫" in t:
        flags.add("music")
        t = t.replace("♪", " ").replace("♫", " ")
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("…", "...")
    before = t
    t = re.sub(r"\s+'(m|s|re|ll|ve|d|t)\b", r"'\1", t, flags=re.I)   # "i 'm" -> "i'm"
    t = re.sub(r"\s+n't\b", "n't", t, flags=re.I)                     # "do n't" -> "don't"
    t = re.sub(r"\b(ca|wo|do|does|did|is|are|was|were|could|would|should|have|has|had) n't\b", r"\1n't", t,
               flags=re.I)
    t = re.sub(r"\b(gon|wan|got) na\b", r"\1na", t, flags=re.I)      # "gon na" -> "gonna"
    t = re.sub(r"\bi\b(?!\.)", "I", t)                                # lone "i" -> "I"
    t = re.sub(r"\s+([?.!,:;])", r"\1", t)                            # "today ?" -> "today?"
    if t != before:
        flags.add("tokens_fixed")
    if C.REMOVE_DISFLUENCIES:
        t2 = re.sub(r"\b(" + "|".join(map(re.escape, C.DISFLUENCIES)) + r")\b[,.]?\s*", "", t, flags=re.I)
        if t2 != t:
            flags.add("disfluency_removed")
        t = t2
    t2 = collapse_repeats(t)
    if t2 != t:
        flags.add("repeat_collapsed")
    t = re.sub(r"\s+", " ", t2).strip(" -–—")
    return t, flags


def collapse_repeats(text: str) -> str:
    """'it's very important it's very important' -> once; 'no no no no' -> 'no'; 'very very' stays."""
    toks = text.split()
    key = [norm(w) for w in toks]
    changed = True
    while changed:
        changed = False
        for n in range(min(8, len(toks) // 2), 0, -1):
            i = 0
            while i + 2 * n <= len(toks):
                gram = key[i:i + n]
                if all(gram) and (n == 1 or len(set(gram)) > 1) and gram == key[i + n:i + 2 * n]:
                    reps = 2
                    while key[i:i + n] == key[i + reps * n:i + (reps + 1) * n]:
                        reps += 1
                    if n > 1 or reps >= C.REPEAT_WORD_MIN:
                        del toks[i + n:i + reps * n]
                        del key[i + n:i + reps * n]
                        changed = True
                i += 1
    return " ".join(toks)


def clean_cue_text(cues: list[Cue]) -> tuple[list[Cue], int]:
    out, n = [], 0
    for c in cues:
        t, flags = fix_text(c.text)
        if t != c.text:
            n += 1
        c.text, c.flags = t, c.flags | flags
        if t:
            out.append(c)
    return out, n


def drop_hallucination_lines(cues: list[Cue]) -> tuple[list[Cue], int]:
    out = [c for c in cues if not any(p.search(c.text) for p in HALLU)]
    return out, len(cues) - len(out)


# ------------------------------------------------------------------ timing
def fix_timing(cues: list[Cue]) -> tuple[list[Cue], int]:
    """Timestamps are rounded to whole seconds, so several cues can share a start and some have zero length.
    Cues that share a start time are spread evenly up to the next distinct start; every cue then ends no later
    than the next one starts. Nothing is ever pushed later, so times cannot drift."""
    cues = sorted(cues, key=lambda c: c.start)          # stable: keeps file order within a second
    n = 0
    i = 0
    while i < len(cues):
        j = i
        while j + 1 < len(cues) and cues[j + 1].start == cues[i].start:
            j += 1
        group = cues[i:j + 1]
        s = group[0].start
        nxt = cues[j + 1].start if j + 1 < len(cues) else None
        end = max(c.end for c in group)
        if end <= s:                                    # zero length: the real cue lasted up to ~1 s
            end = s + max(1.0, C.MIN_CUE_S * len(group))
        if nxt is not None:
            end = min(end, nxt)
        if len(group) > 1 or group[0].end != end:
            step = (end - s) / len(group)
            for k, c in enumerate(group):
                new = (s + k * step, s + (k + 1) * step)
                if (c.start, c.end) != new:
                    c.start, c.end = new
                    c.flags.add("timing_fixed")
                    n += 1
        i = j + 1
    return cues, n


# ------------------------------------------------------------------ loops
def remove_loops(cues: list[Cue]) -> tuple[list[Cue], int]:
    """Drop a cue that repeats one of the last LOOP_LOOKBACK kept cues within LOOP_WINDOW_S (Whisper loops like
    'We are not a language' x34), then cap any >=3-word line at LOOP_VIDEO_MAX copies per video."""
    kept: list[Cue] = []
    removed = 0
    for c in cues:
        k = norm(c.text)
        recent = kept[-C.LOOP_LOOKBACK:]
        hit = next((r for r in reversed(recent) if norm(r.text) == k and c.start - r.start <= C.LOOP_WINDOW_S), None)
        if k and hit is not None:
            if hit is kept[-1]:
                hit.end = max(hit.end, c.end)          # keep the time covered
            hit.flags.add("loop_removed")
            removed += 1
            continue
        kept.append(c)
    counts = Counter(norm(c.text) for c in kept)
    seen: Counter = Counter()
    out = []
    for c in kept:
        k = norm(c.text)
        seen[k] += 1
        if counts[k] > C.LOOP_VIDEO_MAX and len(k.split()) >= 3 and seen[k] > 1:
            removed += 1
            if out:
                out[-1].flags.add("loop_removed")
            continue
        out.append(c)
    return out, removed


# ------------------------------------------------------------------ set-up talk
def drop_setup_chatter(cues: list[Cue]) -> tuple[list[Cue], int]:
    """Remove short 'are we recording? / camera / share the screen' cues near the start or end of a recording."""
    if not cues:
        return cues, 0
    t0, t1 = cues[0].start, max(c.end for c in cues)
    out = []
    for c in cues:
        edge = c.start - t0 <= C.SETUP_EDGE_S or t1 - c.end <= C.SETUP_EDGE_S
        if edge and len(c.text.split()) <= C.SETUP_MAX_WORDS and any(p.search(c.text) for p in SETUP):
            continue
        out.append(c)
    return out, len(cues) - len(out)


# ------------------------------------------------------------------ language
def lang_of(text: str) -> str:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return "en"
    cyr = sum(1 for ch in letters if CYR.match(ch)) / len(letters)
    return "ru" if cyr > C.CYRILLIC_RU_SHARE else "mixed" if cyr > 0 else "en"


def flag_language(cues: list[Cue]) -> tuple[list[Cue], int]:
    n = 0
    for c in cues:
        lang = lang_of(c.text)
        if lang != "en":
            c.flags.add(f"lang_{lang}")
            n += 1
    return cues, n


# ------------------------------------------------------------------ all steps
STEPS = [
    ("text_fixed", clean_cue_text),
    ("hallucination_lines", drop_hallucination_lines),
    ("timing_fixed", fix_timing),
    ("loop_cues_removed", remove_loops),
    ("setup_cues_removed", drop_setup_chatter),
    ("non_english_cues", flag_language),
]


def clean_cues(cues: list[Cue]) -> tuple[list[Cue], dict]:
    stats = {"cues_in": len(cues), "words_in": sum(len(c.text.split()) for c in cues)}
    for name, fn in STEPS:
        cues, n = fn(cues)
        stats[name] = n
    stats["cues_out"] = len(cues)
    stats["words_out"] = sum(len(c.text.split()) for c in cues)
    return cues, stats
