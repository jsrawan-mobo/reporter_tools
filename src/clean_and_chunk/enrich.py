"""Chunk metadata: questions, entities, themes, quality, the text to embed, and (optional) LLM summaries."""
from __future__ import annotations

import json
import re

import config as C
from clean_text import norm
from punctuate import Sentence, _cache, is_question_start, ollama_generate

TAG_Q = re.compile(
    r"(^|[,.\s])(right|okay|ok|you know|you understand|what i mean|yeah|yes|no|correct|huh|alright|all right|"
    r"is that right|is that okay|ready|sorry|what|really|isn't it|don't you|is it|am i right|"
    r"does that make sense|got it|see)\?$", re.I)
PLACE_RE = [(re.compile(rf"\b{re.escape(k)}\b", re.I), v) for k, v in C.PLACES.items()]
ORG_RE = [(re.compile(rf"\b{re.escape(k)}\b", re.I), v) for k, v in C.ORGS.items()]
THEME_RE = {t: [re.compile(p) for p in ps] for t, ps in C.THEMES.items()}
NOT_PEOPLE = {w.lower() for w in C.NOT_PEOPLE} | C.ALWAYS_CAP


def is_filler(s: Sentence) -> bool:
    ws = [norm(w) for w in s.text.split()]
    return all(w in C.FILLER_WORDS for w in ws if w)


def is_question(s: Sentence) -> bool:
    t = s.text.strip(" -\"'")
    return (t.endswith("?") and 4 <= s.words <= 60 and is_question_start(t.split())
            and not (TAG_Q.search(t) and s.words < 12))


def places(text: str) -> list[str]:
    return sorted({v for r, v in PLACE_RE if r.search(text)})


def orgs(text: str) -> list[str]:
    return sorted({v for r, v in ORG_RE if r.search(text)})


def people(text: str, proper: set[str], speaker: str | None) -> list[str]:
    """Capitalised mid-sentence words that are usually capitalised in the corpus and are not places/orgs."""
    found = set()
    place_words = {w for k in C.PLACES for w in k.split()} | {w for k in C.ORGS for w in k.split()}
    for sent in re.split(r"(?<=[.?!])\s+", text):
        toks = sent.split()
        for tok in toks[1:]:
            w = re.sub(r"[^\w'-]", "", tok)
            lw = w.lower()
            if w.isupper() or re.search(r"[A-Z].*[A-Z]", w[1:]):      # PTSD, CRM, ChatGPT: not a person
                continue
            if (w[:1].isupper() and lw in proper and lw not in NOT_PEOPLE and lw not in place_words
                    and not lw.endswith("'s") and len(w) > 2):
                found.add(w)
            elif w.endswith("'s") and w[:1].isupper() and lw[:-2] in proper and lw[:-2] not in NOT_PEOPLE \
                    and lw[:-2] not in place_words:
                found.add(w[:-2])
    if speaker:
        found.add(speaker)
    return sorted(found)


def themes(text: str) -> tuple[list[str], dict]:
    low = text.lower()
    scores = {t: sum(len(r.findall(low)) for r in rs) for t, rs in THEME_RE.items()}
    scores = {t: n for t, n in scores.items() if n}
    picked = [t for t, n in sorted(scores.items(), key=lambda x: -x[1]) if n >= C.THEME_MIN_HITS]
    return picked, scores


def quality(lang: str, loops: bool, wpm: float, filler_share: float) -> float:
    q = 1.0
    q -= 0.3 if lang == "ru" else 0.15 if lang == "mixed" else 0
    q -= 0.2 if loops else 0
    q -= 0.2 if wpm and (wpm < 60 or wpm > 260) else 0
    q -= 0.2 if filler_share > 0.5 else 0
    return round(max(0.0, q), 2)


def header(meta: dict) -> str:
    parts = [meta.get("role"), meta.get("speaker"), meta.get("collection"), meta.get("content_type"),
             (meta.get("date") or "")[:7] or None]
    return "[" + " · ".join(str(p) for p in parts if p) + "]"


# ------------------------------------------------------------------ optional LLM fields
LLM_PROMPT = """You index interview transcripts from a charity that helps Ukrainian refugees in Moldova.
Read the passage and return JSON with exactly these keys:
  "summary": one sentence (max 30 words) saying what is said and by whom,
  "questions": a list of {n} short questions a person might ask that this passage answers,
  "themes": a list chosen ONLY from {themes}.
Context: {context}
Passage:
{text}
"""


def llm_fields(chunk: dict, model: str) -> dict:
    prompt = LLM_PROMPT.format(n=C.LLM_HYPOTHETICAL_QUESTIONS, themes=list(C.THEMES), context=header(chunk),
                               text=chunk["text"])
    kind = f"enrich_{re.sub(r'[^a-z0-9]+', '_', model.lower())}"
    raw = _cache(kind, prompt, lambda p: ollama_generate(p, model, as_json=True))
    try:
        d = json.loads(raw or "")
    except json.JSONDecodeError:
        return {"llm_ok": False}
    qs = [q.strip() for q in d.get("questions", []) if isinstance(q, str) and q.strip()]
    th = [t for t in d.get("themes", []) if t in C.THEMES]
    summ = d.get("summary") if isinstance(d.get("summary"), str) else None
    return {"llm_ok": bool(summ), "summary": summ, "hypothetical_questions": qs[:C.LLM_HYPOTHETICAL_QUESTIONS],
            "llm_themes": th}
