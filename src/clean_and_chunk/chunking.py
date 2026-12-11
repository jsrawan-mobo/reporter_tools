"""Sentences -> retrieval chunks of ~CHUNK_TARGET_WORDS that end on sentence boundaries, with a small overlap."""
from __future__ import annotations

import config as C
from punctuate import Sentence


def split_long(sents: list[Sentence]) -> list[Sentence]:
    """A sentence longer than CHUNK_MAX_WORDS is cut into pieces (times interpolated)."""
    out = []
    for s in sents:
        toks = s.text.split()
        if len(toks) <= C.CHUNK_MAX_WORDS:
            out.append(s)
            continue
        step = C.CHUNK_TARGET_WORDS
        for a in range(0, len(toks), step):
            piece = toks[a:a + step]
            f0, f1 = a / len(toks), min(1.0, (a + len(piece)) / len(toks))
            dur = s.end - s.start
            out.append(Sentence(text=" ".join(piece), start=round(s.start + f0 * dur, 2),
                                end=round(s.start + f1 * dur, 2), words=len(piece), src=s.src,
                                src_start=round(s.src_start + f0 * dur, 2), flags=set(s.flags), lang=s.lang))
    return out


def chunk_sentences(sents: list[Sentence]) -> list[dict]:
    """-> [{'sent_ids': [...], 'overlap': n_sentences_repeated_from_previous_chunk}]"""
    chunks: list[dict] = []
    cur: list[int] = []
    overlap = 0

    def words(ids):
        return sum(sents[i].words for i in ids)

    def close(carry: bool):
        nonlocal cur, overlap
        if len(cur) > overlap:                       # a chunk must have something new
            chunks.append({"sent_ids": cur[:], "overlap": overlap})
        last = cur[-1] if cur else None
        if carry and last is not None and sents[last].words <= C.CHUNK_OVERLAP_MAX_WORDS:
            cur, overlap = [last], 1
        else:
            cur, overlap = [], 0

    for i, s in enumerate(sents):
        if cur:
            gap = s.start - sents[cur[-1]].end
            new_clip = s.src != sents[cur[-1]].src
            if gap > C.CHUNK_GAP_BREAK_S or (new_clip and words(cur) >= C.CHUNK_MIN_WORDS):
                close(carry=False)
            elif words(cur) + s.words > C.CHUNK_MAX_WORDS:
                close(carry=True)
        cur.append(i)
        if words(cur) >= C.CHUNK_TARGET_WORDS:
            close(carry=True)
    if len(cur) > overlap:
        chunks.append({"sent_ids": cur, "overlap": overlap})

    # merge a short tail (new words < CHUNK_MIN_WORDS) into the chunk before it
    merged: list[dict] = []
    for ch in chunks:
        new_ids = ch["sent_ids"][ch["overlap"]:]
        if merged and words(new_ids) < C.CHUNK_MIN_WORDS \
                and words(merged[-1]["sent_ids"]) + words(new_ids) <= C.CHUNK_MAX_WORDS + C.CHUNK_MIN_WORDS \
                and sents[new_ids[0]].start - sents[merged[-1]["sent_ids"][-1]].end <= C.CHUNK_GAP_BREAK_S:
            merged[-1]["sent_ids"] += [i for i in new_ids if i not in merged[-1]["sent_ids"]]
        else:
            merged.append(ch)
    return merged
