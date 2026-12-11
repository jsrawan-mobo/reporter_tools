"""Turn cleaned cues into punctuated sentences with start/end times.

Every backend returns one output token per input word (same words, only punctuation/case changed), so word
timings survive. Backends:
  rules  - offline, instant: cue boundaries + question-word rules (default)
  ollama - local LLM via Ollama; any window whose words come back changed falls back to rules
  model  - deepmultilingualpunctuation (pip install deepmultilingualpunctuation); same fallback
Answers from ollama/model are cached in .cache/, so re-runs on an updated zip only process new text.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from dataclasses import dataclass, field

import config as C
from clean_text import lang_of, norm
from srt_io import Cue

TERMINAL = re.compile(r"[.?!]+[\"')\]]*$")


@dataclass
class Word:
    text: str
    start: float
    end: float
    cue: int                          # index of the cue it came from
    cue_first: bool                   # first word of its cue


@dataclass
class Sentence:
    text: str
    start: float
    end: float
    words: int
    src: str
    src_start: float
    flags: set = field(default_factory=set)
    lang: str = "en"


def words_from_cues(cues: list[Cue]) -> list[Word]:
    """Split cues into words; each word gets a share of its cue's time in proportion to its length."""
    out = []
    for i, c in enumerate(cues):
        toks = c.text.split()
        if not toks:
            continue
        total = sum(len(t) + 1 for t in toks)
        t = c.start
        for j, tok in enumerate(toks):
            d = (c.end - c.start) * (len(tok) + 1) / total
            out.append(Word(tok, t, t + d, i, j == 0))
            t += d
    return out


def proper_nouns(all_cues: list[list[Cue]]) -> set[str]:
    """Lower-cased words that are capitalised >=70% of the time when NOT the first word of a cue or sentence
    (every cue starts with a capital, so only mid-cue capitals tell us anything)."""
    caps, total = {}, {}
    for cues in all_cues:
        for c in cues:
            toks = c.text.split()
            for j in range(1, len(toks)):
                if TERMINAL.search(toks[j - 1]):
                    continue
                w = re.sub(r"[^\w'-]", "", toks[j])
                if not w or not w[0].isalpha():
                    continue
                lw = w.lower()
                total[lw] = total.get(lw, 0) + 1
                caps[lw] = caps.get(lw, 0) + w[0].isupper()
    found = {w for w in total if total[w] >= 2 and caps[w] / total[w] >= 0.7 and w != "i"}
    places = {w for k in C.PLACES for w in [k] if " " not in k}
    return found | C.ALWAYS_CAP | places


def is_question_start(words: list[str]) -> bool:
    w = [norm(x) for x in words[:3]]
    w = [x for x in w if x]
    if not w:
        return False
    if w[0] in C.Q_WORDS:
        return True
    return len(w) >= 2 and w[0] in C.AUX_WORDS and w[1] in C.SUBJECT_WORDS


def _cased(word: str, first: bool, proper: set[str]) -> str:
    core = norm(word)
    base = core[:-2] if core.endswith("'s") else core
    if first or core == "i" or core.startswith("i'") or core in proper or base in proper:
        return word[:1].upper() + word[1:]
    return word[:1].lower() + word[1:] if word[:1].isupper() and not word[1:2].isupper() else word


# canonical spelling for names that only differ in case ("moldova for peace" -> "Moldova for Peace")
_CASE_FIX = [(re.compile(rf"\b{re.escape(k)}\b", re.I), v)
             for k, v in {**C.PLACES, **C.ORGS}.items() if k == v.lower()]


def fix_name_case(text: str) -> str:
    for r, v in _CASE_FIX:
        text = r.sub(v, text)
    return text


# ------------------------------------------------------------------ backend: rules
def rules_tokens(words: list[Word], proper: set[str]) -> list[str]:
    """Sentence break at a cue boundary unless the previous cue ends in a dangling word ('the', 'and', 'my' ...);
    existing . ? ! are kept; a sentence gets '?' if it starts like a question, else '.'."""
    # group word indices into sentences
    sents: list[list[int]] = []
    for i, w in enumerate(words):
        if not sents:
            sents.append([i])
            continue
        prev = words[sents[-1][-1]]
        cur = sents[-1]
        if TERMINAL.search(prev.text):
            new = True                                   # the transcript already ended the sentence
        elif not w.cue_first:
            new = False
        elif len(cur) >= C.MAX_SENTENCE_WORDS * 0.75:
            new = True
        else:
            joins = (norm(prev.text) in C.DANGLING                     # "...with all the" | "ukrainians"
                     or norm(w.text) in C.CONTINUATION                 # "...Moldova" | "For peace"
                     or (len(cur) < C.JOIN_SHORT_WORDS                 # short fragment, not "Okay"/"Yes"
                         and not all(norm(words[j].text) in C.FILLER_WORDS for j in cur)))
            new = not joins
        if new:
            sents.append([i])
        else:
            sents[-1].append(i)
    out = [w.text for w in words]
    for s in sents:
        for k, i in enumerate(s):
            out[i] = _cased(words[i].text, k == 0, proper)
        last = s[-1]
        if not TERMINAL.search(out[last]):
            out[last] = out[last].rstrip(",;:-") + ("?" if is_question_start([words[i].text for i in s]) else ".")
    return out


# ------------------------------------------------------------------ backends: ollama / model
def _cache(kind: str, text: str, fn):
    d = C.CACHE_DIR / kind
    d.mkdir(parents=True, exist_ok=True)
    f = d / (hashlib.sha1(text.encode()).hexdigest() + ".txt")
    if f.exists():
        return f.read_text()
    out = fn(text)
    if out is not None:
        f.write_text(out)
    return out


def ollama_generate(prompt: str, model: str, as_json: bool = False, timeout: int = 300) -> str | None:
    body = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0}}
    if as_json:
        body["format"] = "json"
    req = urllib.request.Request(f"{C.OLLAMA_URL}/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["response"]
    except Exception as e:                                        # noqa: BLE001 - report and fall back
        print(f"    ollama error: {e}")
        return None


PUNCT_PROMPT = ("Add punctuation (. , ? !) and fix capitalization in this speech transcript. Do NOT add, remove, "
                "reorder, translate or change any words. Return only the corrected text.\n\nTranscript:\n")


def align(words: list[Word], punctuated: str | None) -> list[str] | None:
    """Map the backend's text back onto our words. None if the words were changed."""
    if not punctuated:
        return None
    toks = punctuated.split()
    out: list[str] = []
    for t in toks:
        if not norm(t):                                           # stray "-" or "..."
            if out and re.fullmatch(r"[.?!,;:]+", t):
                out[-1] += t
            continue
        out.append(t)
    if [norm(t) for t in out] != [norm(w.text) for w in words]:
        return None
    return out


def windows(words: list[Word], size: int) -> list[tuple[int, int]]:
    """Word ranges of about `size` words, cut at cue boundaries."""
    spans, s = [], 0
    for i in range(1, len(words) + 1):
        if i == len(words) or (i - s >= size and words[i].cue_first):
            spans.append((s, i))
            s = i
    return spans


def backend_tokens(words: list[Word], proper: set[str], backend: str, model: str, stats: dict) -> list[str]:
    if backend == "rules":
        return rules_tokens(words, proper)
    if backend == "model":
        from deepmultilingualpunctuation import PunctuationModel   # optional dependency
        pm = backend_tokens.__dict__.setdefault("_pm", PunctuationModel())
        call = lambda text: pm.restore_punctuation(text)           # noqa: E731
        kind = "punct_model"
    else:
        call = lambda text: ollama_generate(PUNCT_PROMPT + text, model)  # noqa: E731
        kind = f"punct_ollama_{re.sub(r'[^a-z0-9]+', '_', model.lower())}"
    out: list[str] = []
    for a, b in windows(words, C.PUNCT_WINDOW_WORDS):
        win = words[a:b]
        text = " ".join(w.text for w in win)
        got = align(win, _cache(kind, text, call))
        if got is None:
            got = rules_tokens(win, proper)
            stats["punct_fallback_windows"] = stats.get("punct_fallback_windows", 0) + 1
        out.extend(got)
    # first word of each sentence upper-case, mid-sentence cue starts lower-case (LLMs leave them as they were)
    for i, w in enumerate(words):
        first = i == 0 or bool(TERMINAL.search(out[i - 1]))
        out[i] = _cased(out[i], first, proper) if (first or w.cue_first) else out[i]
    if out and not TERMINAL.search(out[-1]):
        out[-1] += "."
    return out


# ------------------------------------------------------------------ sentences
def to_sentences(cues: list[Cue], proper: set[str], backend: str = "rules", model: str = C.OLLAMA_MODEL,
                 stats: dict | None = None) -> list[Sentence]:
    stats = stats if stats is not None else {}
    words = words_from_cues(cues)
    if not words:
        return []
    toks = backend_tokens(words, proper, backend, model, stats)
    sents: list[Sentence] = []
    cur: list[int] = []

    def emit():
        if not cur:
            return
        first, last = words[cur[0]], words[cur[-1]]
        text = fix_name_case(" ".join(toks[i] for i in cur))
        cue_ids = sorted({words[i].cue for i in cur})
        flags = set().union(*(cues[k].flags for k in cue_ids))
        c0 = cues[first.cue]
        sents.append(Sentence(text=text, start=round(first.start, 2), end=round(last.end, 2), words=len(cur),
                              src=c0.src, src_start=round(c0.src_start + (first.start - c0.start), 2),
                              flags=flags, lang=lang_of(text)))

    for i in range(len(words)):
        if cur and words[i].cue_first and cues[words[i].cue].src != cues[words[cur[-1]].cue].src:
            emit()                                                    # never join across merged clips
            cur = []
        cur.append(i)
        if TERMINAL.search(toks[i]) or len(cur) >= C.MAX_SENTENCE_WORDS:
            emit()
            cur = []
    emit()
    return sents
