"""Clean + chunk the transcripts zip in clean_and_chunk/data/.

    uv run python clean_and_chunk/run.py                      # newest zip in data/, rule-based punctuation
    uv run python clean_and_chunk/run.py --punct ollama       # punctuate with a local Ollama model
    uv run python clean_and_chunk/run.py --llm-enrich         # + summaries / hypothetical questions via Ollama
    uv run python clean_and_chunk/run.py --zip path/to/other.zip

Steps (each one is logged per file in output/files.csv and per document in output/documents.csv):
  1  read every *_optimized.srt in the zip
  2  metadata from folder/file names (+ manifest_overrides.csv)
  3  exclude content types in EXCLUDE_CONTENT_TYPES (music)
  4  drop duplicates (exact copies, files contained in bigger files)
  5  clean cues: text fixes, Whisper credit lines, timing, loops, set-up chatter, language flags
  6  merge folders of tiny clips into one document (after dropping broken clips)
  7  punctuate and split into sentences (rules | ollama | model)
  8  chunk on sentence boundaries with overlap
  9  chunk metadata (questions, entities, themes, quality, embed_text [, LLM summary/questions])
Outputs in output/: chunks.parquet, chunks.jsonl, sentences.parquet, documents.csv, files.csv,
clean_text/<video_id>.txt, run_info.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd  # noqa: E402

import config as C  # noqa: E402
import enrich as E  # noqa: E402
from chunking import chunk_sentences, split_long  # noqa: E402
from clean_text import clean_cues  # noqa: E402
from dedupe import find_duplicates  # noqa: E402
from metadata import apply_overrides, derive, load_overrides, slug, unique_ids  # noqa: E402
from punctuate import proper_nouns, to_sentences  # noqa: E402
from srt_io import Cue, file_sha, find_zip, parse_srt, read_zip  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


def mmss(t: float) -> str:
    t = int(t)
    return f"{t // 3600:d}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def duration(cues: list[Cue]) -> float:
    return max((c.end for c in cues), default=0.0) - min((c.start for c in cues), default=0.0)


def word_count(cues: list[Cue]) -> int:
    return sum(len(c.text.split()) for c in cues)


# ------------------------------------------------------------------ steps 1-4
def load_files(zip_path: Path, keep_music: bool) -> list[dict]:
    overrides = load_overrides()
    recs = []
    for f in read_zip(zip_path):
        cues = parse_srt(f.text, src=f.path)
        meta = apply_overrides(derive(f.path), overrides)
        if keep_music and meta["content_type"] == "music":
            meta["include"] = True
        recs.append({**meta, "sha": f.sha, "cues": cues, "cues_raw": len(cues), "words_raw": word_count(cues),
                     "duration_s": round(duration(cues), 1), "status": "kept", "dup_of": None, "reason": None})
    for r in recs:
        if not r["cues"]:
            r["status"], r["reason"] = "empty", "no cues"
        elif not r["include"]:
            r["status"], r["reason"] = "excluded", f"content_type={r['content_type']}"
    live = [r for r in recs if r["status"] == "kept"]
    dups = find_duplicates([{"source_path": r["source_path"], "sha": r["sha"], "duration": r["duration_s"],
                             "date": r["date"], "text": " ".join(c.text for c in r["cues"])} for r in live])
    for r in live:
        if r["source_path"] in dups:
            r["status"] = "duplicate"
            r["dup_of"], r["reason"] = dups[r["source_path"]]
    unique_ids([r for r in recs if r["status"] == "kept"])     # ids only need to be unique among kept files
    return recs


# ------------------------------------------------------------------ steps 5-6
def build_documents(recs: list[dict]) -> list[dict]:
    kept = [r for r in recs if r["status"] == "kept"]
    for r in kept:
        r["cues"], r["clean"] = clean_cues(r["cues"])
        if not r["cues"]:
            r["status"], r["reason"] = "empty_after_cleaning", "nothing left"
    kept = [r for r in kept if r["status"] == "kept"]

    # auto merge groups: folders full of tiny clips
    by_folder: dict[str, list[dict]] = {}
    for r in kept:
        by_folder.setdefault(r["folder"], []).append(r)
    for folder, rs in by_folder.items():
        if len(rs) >= C.MERGE_MIN_CLIPS and statistics.median(r["duration_s"] for r in rs) < C.MERGE_MEDIAN_S:
            for r in rs:
                r["merge_group"] = r["merge_group"] or folder

    docs: list[dict] = []
    groups: dict[str, list[dict]] = {}
    for r in kept:
        if r["merge_group"]:
            groups.setdefault(r["merge_group"], []).append(r)
        else:
            docs.append(make_doc([r], None))
    for g, rs in groups.items():
        good = []
        for r in rs:
            w, d = word_count(r["cues"]), max(duration(r["cues"]), 1.0)
            if w < C.CLIP_MIN_WORDS or w / (d / 60) > C.CLIP_MAX_WPM:
                r["status"], r["reason"] = "dropped_clip", f"{w} words, {w / (d / 60):.0f} wpm"
            else:
                good.append(r)
        if good:
            docs.append(make_doc(sorted(good, key=lambda r: r["source_path"]), g))
    return docs


def make_doc(rs: list[dict], group: str | None) -> dict:
    first = rs[0]
    meta = {k: first[k] for k in ("video_id", "title", "collection", "role", "speaker", "date", "content_type")}
    if group:
        name = PurePosixPath(group).name
        date = next((r["date"] for r in rs if r["date"]), None)
        meta.update(video_id=slug(f"{(date or 'nodate').replace('-', '')}_{name}"), title=name.replace("_", " "),
                    speaker=None, date=date)
    cues: list[Cue] = []
    offset = 0.0
    stats: Counter = Counter()
    for r in rs:
        r["doc_id"] = meta["video_id"]
        stats.update(r["clean"])
        t0 = min(c.start for c in r["cues"])
        for c in r["cues"]:
            c.start, c.end = c.start - t0 + offset, c.end - t0 + offset
            cues.append(c)
        offset = max(c.end for c in cues) + (C.CLIP_GAP_S if group else 0.0)
    return {**meta, "cues": cues, "source_paths": [r["source_path"] for r in rs], "merged": bool(group),
            "clean": dict(stats)}


# ------------------------------------------------------------------ steps 8-9
def chunk_rows(doc: dict, sents, proper: set[str], backend: str, llm_model: str | None) -> list[dict]:
    plan = [ch for ch in chunk_sentences(sents)          # drop chunks that are only "Thank you." etc.
            if not all(E.is_filler(sents[i]) for i in ch["sent_ids"][ch["overlap"]:])]
    vid = doc["video_id"]
    total = max((s.end for s in sents), default=0.0) or 1.0
    q_idx = [i for i, s in enumerate(sents) if E.is_question(s)]
    rows = []
    for n, ch in enumerate(plan):
        ids = ch["sent_ids"]
        new_ids = ids[ch["overlap"]:]
        ss = [sents[i] for i in ids]
        text = " ".join(s.text for s in ss)
        start, end = ss[0].start, ss[-1].end
        words = sum(s.words for s in ss)
        flags = set().union(*(s.flags for s in ss))
        langs = {s.lang for s in ss}
        lang = "ru" if langs == {"ru"} else "mixed" if langs - {"en"} else "en"
        fill = [s for s in ss if E.is_filler(s)]
        qs = [sents[i].text for i in new_ids if i in q_idx]
        prev_q = next((sents[i].text for i in reversed(q_idx)
                       if i < new_ids[0] and sents[new_ids[0]].start - sents[i].end <= C.PREV_QUESTION_WINDOW_S),
                      None)
        q_words = sum(sents[i].words for i in new_ids if i in q_idx)
        new_words = sum(sents[i].words for i in new_ids) or 1
        if doc["content_type"] in C.INTERVIEW_TYPES:
            qa_role = "question" if q_words / new_words >= 0.5 else "answer" if (prev_q or qs) else "narration"
        else:
            qa_role = "discussion" if qs else "narration"
        th, th_scores = E.themes(text)
        wpm = round(words / max((end - start) / 60, 1e-6)) if end > start else 0
        row = {
            "chunk_id": f"{vid}#{n:03d}",
            "video_id": vid,
            "chunk_index": n,
            "n_chunks": len(plan),
            "prev_chunk_id": f"{vid}#{n - 1:03d}" if n else None,
            "next_chunk_id": f"{vid}#{n + 1:03d}" if n + 1 < len(plan) else None,
            "title": doc["title"], "collection": doc["collection"], "role": doc["role"], "speaker": doc["speaker"],
            "date": doc["date"], "year_month": (doc["date"] or "")[:7] or None, "content_type": doc["content_type"],
            "start": start, "end": end, "duration": round(end - start, 1), "start_hms": mmss(start),
            "rel_pos": round(start / total, 3),
            "source_file": ss[0].src, "source_start": ss[0].src_start,
            "source_files": sorted({s.src for s in ss}),
            "text": text,
            "words": words, "overlap_words": sum(sents[i].words for i in ids[:ch["overlap"]]), "wpm": wpm,
            "lang": lang, "has_non_english": lang != "en",
            "loops_removed": "loop_removed" in flags, "music": "music" in flags,
            "timing_fixed": "timing_fixed" in flags, "punct_backend": backend,
            "filler_share": round(sum(s.words for s in fill) / max(words, 1), 2),
            "contains_question": bool(qs), "questions": qs, "prev_question": prev_q, "qa_role": qa_role,
            "people": E.people(text, proper, doc["speaker"]), "places": E.places(text), "orgs": E.orgs(text),
            "themes": th, "theme_scores": json.dumps(th_scores),
        }
        row["quality"] = E.quality(lang, row["loops_removed"], wpm, row["filler_share"])
        if llm_model:
            row.update(E.llm_fields(row, llm_model))
        body = " ".join(s.text for s in ss if s not in fill) or text
        summary = row.get("summary")
        row["embed_text"] = f"{E.header(row)} {summary + ' ' if summary else ''}{body}"
        rows.append(row)
    return rows


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", help="zip to read (default: newest .zip in clean_and_chunk/data/)")
    ap.add_argument("--out", default=str(C.OUT_DIR), help="output folder (default: clean_and_chunk/output/)")
    ap.add_argument("--punct", choices=["rules", "ollama", "model"], default=C.PUNCT_BACKEND)
    ap.add_argument("--ollama-model", default=C.OLLAMA_MODEL, help="model for --punct ollama")
    ap.add_argument("--llm-enrich", action="store_true", help="add summary + hypothetical questions via Ollama")
    ap.add_argument("--llm-model", default=C.LLM_ENRICH_MODEL)
    ap.add_argument("--keep-music", action="store_true", help="also chunk music videos")
    a = ap.parse_args()

    t_start = time.time()
    if a.punct == "ollama" or a.llm_enrich:
        import urllib.request
        try:
            with urllib.request.urlopen(f"{C.OLLAMA_URL}/api/tags", timeout=5) as r:
                have = {m["name"] for m in json.loads(r.read())["models"]}
        except Exception:                                          # noqa: BLE001
            raise SystemExit(f"Ollama is not reachable at {C.OLLAMA_URL} - start it with `ollama serve`")
        for m in {a.ollama_model if a.punct == "ollama" else None, a.llm_model if a.llm_enrich else None} - {None}:
            if m not in have and f"{m}:latest" not in have:
                raise SystemExit(f"Ollama model {m!r} not pulled - run `ollama pull {m}` (have: {sorted(have)})")
    zip_path = find_zip(a.zip)
    out = Path(a.out)
    log(f"input  {zip_path}")
    log(f"output {out}")

    recs = load_files(zip_path, a.keep_music)
    st = Counter(r["status"] for r in recs)
    log(f"[1-4] {len(recs)} transcripts: {dict(st)}")

    docs = build_documents(recs)
    log(f"[5-6] cleaned; {len(docs)} documents ({sum(d['merged'] for d in docs)} merged from clip folders)")

    proper = proper_nouns([d["cues"] for d in docs]) | {d["speaker"].lower() for d in docs if d["speaker"]}
    all_sent_rows, all_chunks, doc_rows = [], [], []
    for k, d in enumerate(docs, 1):
        pstats: dict = {}
        sents = split_long(to_sentences(d["cues"], proper, a.punct, a.ollama_model, pstats))
        if a.punct != "rules":
            log(f"  [{k}/{len(docs)}] {d['video_id']}: {len(sents)} sentences"
                + (f", {pstats.get('punct_fallback_windows', 0)} windows fell back to rules" if pstats else ""))
        rows = chunk_rows(d, sents, proper, a.punct, a.llm_model if a.llm_enrich else None) if sents else []
        all_chunks += rows
        for i, s in enumerate(sents):
            all_sent_rows.append({"video_id": d["video_id"], "sent_idx": i, "start": s.start, "end": s.end,
                                  "text": s.text, "words": s.words, "lang": s.lang,
                                  "is_question": E.is_question(s), "is_filler": E.is_filler(s),
                                  "flags": sorted(s.flags), "source_file": s.src, "source_start": s.src_start})
        doc_rows.append({
            **{k2: d[k2] for k2 in ("video_id", "title", "collection", "role", "speaker", "date", "content_type")},
            "n_files": len(d["source_paths"]), "source_paths": "; ".join(d["source_paths"]),
            "duration_min": round(duration(d["cues"]) / 60, 1),
            "words_raw": d["clean"].get("words_in", 0), "words_clean": sum(s.words for s in sents),
            "n_sentences": len(sents), "n_questions": sum(E.is_question(s) for s in sents), "n_chunks": len(rows),
            **{f"clean_{k2}": v for k2, v in d["clean"].items() if k2 not in ("words_in", "words_out")},
            **({"punct_fallback_windows": pstats.get("punct_fallback_windows", 0)} if a.punct != "rules" else {}),
        })
        d["sents"] = sents
    log(f"[7-9] {len(all_sent_rows)} sentences -> {len(all_chunks)} chunks")

    # ---------------------------------------------------------- write
    out.mkdir(parents=True, exist_ok=True)
    for name in ("chunks.parquet", "chunks.jsonl", "sentences.parquet", "documents.csv", "files.csv",
                 "run_info.json"):
        (out / name).unlink(missing_ok=True)
    shutil.rmtree(out / "clean_text", ignore_errors=True)
    (out / "clean_text").mkdir()

    chunks = pd.DataFrame(all_chunks)
    chunks.to_parquet(out / "chunks.parquet", index=False)
    with open(out / "chunks.jsonl", "w") as f:
        for r in all_chunks:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pd.DataFrame(all_sent_rows).to_parquet(out / "sentences.parquet", index=False)
    pd.DataFrame(doc_rows).to_csv(out / "documents.csv", index=False)

    file_cols = ["source_path", "status", "reason", "dup_of", "doc_id", "video_id", "collection", "content_type",
                 "role", "speaker", "date", "cues_raw", "words_raw", "duration_s", "sha"]
    frows = []
    for r in recs:
        row = {c: r.get(c) for c in file_cols}
        row.update({f"clean_{k}": v for k, v in (r.get("clean") or {}).items()})
        frows.append(row)
    pd.DataFrame(frows).to_csv(out / "files.csv", index=False)

    for d in docs:
        lines = [f"# {d['title']}  ({d['video_id']})",
                 f"# {d['collection']} | {d['content_type']} | {d['role'] or '-'} | {d['speaker'] or '-'} | "
                 f"{d['date'] or 'no date'}",
                 f"# sources: {'; '.join(d['source_paths'])}", ""]
        prev_src = None
        for s in d["sents"]:
            if d["merged"] and s.src != prev_src:
                lines += ["", f"## {PurePosixPath(s.src).name}"]
                prev_src = s.src
            lines.append(f"[{mmss(s.start)}] {s.text}")
        (out / "clean_text" / f"{d['video_id']}.txt").write_text("\n".join(lines) + "\n")

    info = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "zip": zip_path.name, "zip_sha256": file_sha(zip_path),
        "punct_backend": a.punct, "ollama_model": a.ollama_model if a.punct == "ollama" else None,
        "llm_enrich_model": a.llm_model if a.llm_enrich else None,
        "files": dict(st), "documents": len(docs), "sentences": len(all_sent_rows), "chunks": len(all_chunks),
        "seconds": round(time.time() - t_start, 1),
        "config": {k: (sorted(v) if isinstance(v, set) else v) for k, v in vars(C).items()
                   if k.isupper() and not isinstance(v, Path)},
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str))

    # ---------------------------------------------------------- summary
    tot = Counter()
    for d in docs:
        tot.update({k: v for k, v in d["clean"].items() if isinstance(v, int)})
    log("\ncleaning totals: " + ", ".join(f"{k}={v}" for k, v in tot.items()))
    if len(chunks):
        log(f"chunks: median {int(chunks.words.median())} words, "
            f"{int(chunks.contains_question.sum())} with questions, "
            f"{int(chunks.has_non_english.sum())} non-English, quality<0.6: {int((chunks.quality < 0.6).sum())}")
    log(f"done in {time.time() - t_start:.1f}s -> {out}")


if __name__ == "__main__":
    main()
