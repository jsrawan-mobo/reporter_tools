"""Compare LLMs (or none) as the "editor's brain": pick, trim and order interview answers for a question.

The same steps for every model, with the same candidates and prompts:
  1  candidates  search the index for the question (top --k chunks; interviews only unless --all-content)
  2  judge       the LLM scores each candidate (on topic, emotion, clarity, quotable), says whether the
                 person (not the interviewer) answers, and picks the first/last transcript line to keep
  3  select      the LLM picks at most one answer per person and orders them, plus a title and description
     ("none" = no LLM: similarity order, one per person, the top --clips)
Then two tests against human decisions:
  A  --gold-dir     folders with a cuts.csv (hand-made videos): how many of the hand-picked answers each
                    model's final video contains (precision is a lower bound: other good answers exist)
  B  --rerank-dir   folders with a rerank.csv (hand-reranked central points): does the model keep/drop the
                    same candidates as the person did?

    poetry run python src/scripts/llm_compare.py --models none ollama:llama3.1:8b ollama:qwen2.5:7b \\
        --gold-dir "<…>/long-form-videos" --rerank-dir "<…>/reranked-videos"
    # add gemini:<model> / openai:<model> only with approval: they send transcripts to Google / OpenAI

Questions: the --gold-dir folder names ("01 What is your hope for Ukraine…" -> the question), or --questions.
Writes outputs/llm-compare/<date-time>/: report.md, results.csv, judgments.csv, plans/<model>/<question>.json
Nothing is written to the input folder; no interview text goes into the repo.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "src"), str(REPO / "src" / "embeddings")]
import os  # noqa: E402

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd  # noqa: E402

from llm import Reranker, get_llm  # noqa: E402
from project_config import setting  # noqa: E402

OUT = REPO / "src" / "clean_and_chunk" / "output"
DRIVE_PREFIX = "HFundsMarketing/content/"
INTERVIEWER = setting("qa_longform", "interviewer", "the interviewer")

SYSTEM = (
    "You help a video editor choose interview answers for a short documentary video. The interviews were "
    "transcribed and translated to English automatically, so wording can be rough. Speakers are not labelled: "
    f"the interviewer ({INTERVIEWER}) and the interviewee are mixed in the numbered lines. "
    "Judge only what the interviewee says. Reply with JSON only."
)
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "answers_question": {"type": "boolean"},
        "interviewer_only": {"type": "boolean"},
        "on_topic": {"type": "integer", "minimum": 1, "maximum": 5},
        "emotion": {"type": "integer", "minimum": 1, "maximum": 5},
        "clarity": {"type": "integer", "minimum": 1, "maximum": 5},
        "quotable": {"type": "integer", "minimum": 1, "maximum": 5},
        "first_line": {"type": "integer"},
        "last_line": {"type": "integer"},
        "keep": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["answers_question", "interviewer_only", "on_topic", "emotion", "clarity", "quotable",
                 "first_line", "last_line", "keep", "reason"],
}
SELECT_SCHEMA = {
    "type": "object",
    "properties": {"order": {"type": "array", "items": {"type": "integer"}},
                   "title": {"type": "string"}, "description": {"type": "string"}},
    "required": ["order", "title", "description"],
}
SCORES = ("on_topic", "emotion", "clarity", "quotable")


def judge_prompt(question: str, speaker: str, lines: list[str]) -> str:
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(lines, 1))
    return (
        f"The video answers one question: \"{question}\"\n\n"
        f"Interviewee: {speaker}\nTranscript excerpt:\n{numbered}\n\n"
        "Judge this excerpt:\n"
        "- answers_question: does the interviewee answer this question here?\n"
        f"- interviewer_only: is it mostly {INTERVIEWER} talking, small talk, or recording setup?\n"
        "- scores 1-5: on_topic (about this question), emotion (moves a viewer), clarity (makes sense on its "
        "own, readable translation), quotable (has one strong line worth showing on screen)\n"
        "- first_line, last_line: the line numbers of the best self-contained answer (leave out the "
        "interviewer's lines and small talk around it)\n"
        "- keep: true only if it would be a good clip in this video\n"
        "- reason: one short sentence"
    )


def select_prompt(question: str, items: list[dict], max_clips: int) -> str:
    rows = "\n".join(
        f"{it['id']} | {it['speaker']} | " + "/".join(str(it[s]) for s in SCORES) + f" | {it['excerpt']}"
        for it in items)
    return (
        f"The video answers one question: \"{question}\"\n"
        "Candidate answers (id | person | on_topic/emotion/clarity/quotable | start of the answer):\n"
        f"{rows}\n\n"
        f"Choose up to {max_clips} answers for the video, at most ONE per person. Order them like an editor: "
        "open with a clear, direct answer, vary the people and the mood, and end on the strongest, most "
        "memorable answer. Return their ids in order (order), a YouTube title (title) and a one-sentence "
        "description (description)."
    )


# ------------------------------------------------------------------ data
def load_data():
    chunks = pd.read_parquet(OUT / "chunks.parquet")
    sents = pd.read_parquet(OUT / "sentences.parquet", columns=["video_id", "start", "end", "text", "source_file",
                                                                 "source_start", "is_filler"])
    sents["folder"] = sents["source_file"].map(lambda p: str(Path(p).parent))
    sents["v0"] = sents["source_start"]
    sents["v1"] = sents["source_start"] + (sents["end"] - sents["start"])
    return chunks, sents


def chunk_lines(sents: pd.DataFrame, chunk) -> pd.DataFrame:
    s = sents[(sents["video_id"] == chunk["video_id"]) & (sents["start"] >= chunk["start"] - 0.05)
              & (sents["end"] <= chunk["end"] + 0.05) & ~sents["is_filler"]]
    return s.sort_values("start")


def search(question: str, k: int, interviews_only: bool, qdrant_path: str | None):
    import config as EC
    from embedder import Embedder
    from qdrant_client import models
    from qdrant_store import get_client

    client = get_client(path=qdrant_path) if qdrant_path else get_client()
    flt = models.Filter(must=[models.FieldCondition(key="content_type", match=models.MatchValue(value="interview"))]) \
        if interviews_only else None
    hits = client.query_points(EC.COLLECTION, query=Embedder().embed_query(question).tolist(), limit=k,
                               with_payload=True, query_filter=flt).points
    client.close()
    return [(h.score, h.payload) for h in hits]


def candidates(question: str, chunks, sents, k: int, interviews_only: bool, qdrant_path: str | None) -> list[dict]:
    by_id = chunks.set_index("chunk_id")
    out = []
    for rank, (score, p) in enumerate(search(question, k, interviews_only, qdrant_path), 1):
        c = by_id.loc[p["chunk_id"]]
        lines = chunk_lines(sents, c)
        if lines.empty:
            continue
        out.append({"id": rank, "rank": rank, "similarity": round(score, 3), "chunk_id": p["chunk_id"],
                    "speaker": p.get("speaker") or p.get("title") or "?", "role": p.get("role") or "",
                    "folder": lines["folder"].iloc[0], "lines": lines["text"].tolist(),
                    "t0": lines["v0"].tolist(), "t1": lines["v1"].tolist()})
    return out


# ------------------------------------------------------------------ the brain
def judge(llm, question: str, cand: dict) -> dict:
    a = llm.json(SYSTEM, judge_prompt(question, cand["speaker"], cand["lines"]), JUDGE_SCHEMA)
    n = len(cand["lines"])
    if a is None:
        return {"keep": False, "failed": True, **{s: 0 for s in SCORES}, "first_line": 1, "last_line": n,
                "answers_question": False, "interviewer_only": False, "reason": "no valid answer"}
    first = min(max(int(a.get("first_line") or 1), 1), n)
    last = min(max(int(a.get("last_line") or n), first), n)
    a.update(first_line=first, last_line=last, failed=False)
    for s in SCORES:
        a[s] = int(min(max(int(a.get(s) or 0), 0), 5))
    a["keep"] = bool(a.get("keep")) and bool(a.get("answers_question")) and not a.get("interviewer_only")
    return a


def one_per_person(items: list[dict]) -> list[dict]:
    seen, out = set(), []
    for it in items:
        key = it["speaker"].lower()
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


def plan_for(llm, question: str, cands: list[dict], max_clips: int, log, reranker=None, judge_top: int = 15) -> dict:
    """The edit plan: judgments for every candidate, then the chosen clips in film order.

    With a reranker, candidates are first reordered by its score; an LLM then judges only the top judge_top.
    """
    name = "+".join(x for x in (reranker.name if reranker else "", "" if llm.provider == "none" and reranker else llm.name) if x)
    if reranker:
        scores = reranker.score(question, [" ".join(c["lines"]) for c in cands])
        cands = [dict(c, rerank_score=round(s, 4)) for s, c in sorted(zip(scores, cands), key=lambda x: -x[0])]
        if llm.provider != "none":
            cands = cands[:judge_top]
    if llm.provider == "none":
        clips = one_per_person(cands)[:max_clips]
        return {"model": name, "question": question, "title": question, "description": "",
                "judgments": {}, "clips": [{**c, "t_start": c["t0"][0], "t_end": c["t1"][-1]} for c in clips]}
    judgments = {}
    for i, c in enumerate(cands, 1):
        judgments[c["id"]] = judge(llm, question, c)
        if i % 10 == 0 or i == len(cands):
            log(f"    {llm.name}: judged {i}/{len(cands)}")
    kept = []
    for c in cands:
        j = judgments[c["id"]]
        if j["keep"]:
            f, l = j["first_line"] - 1, j["last_line"] - 1
            kept.append({**c, **{s: j[s] for s in SCORES}, "total": sum(j[s] for s in SCORES),
                         "t_start": c["t0"][f], "t_end": c["t1"][l],
                         "excerpt": " ".join(" ".join(c["lines"][f:l + 1]).split()[:30])})
    kept.sort(key=lambda x: (-x["total"], x["rank"]))
    choice = llm.json(SYSTEM, select_prompt(question, kept, max_clips), SELECT_SCHEMA) if kept else None
    by_id = {k["id"]: k for k in kept}
    order = [by_id[i] for i in (choice or {}).get("order", []) if i in by_id]
    if not order:                                   # no valid answer: best scores first
        order = kept
    clips = one_per_person(order)[:max_clips]
    return {"model": name, "question": question, "title": (choice or {}).get("title", ""),
            "description": (choice or {}).get("description", ""),
            "judgments": {str(k): v for k, v in judgments.items()}, "clips": clips}


# ------------------------------------------------------------------ test A: hand-made videos
def load_gold(folder: Path) -> pd.DataFrame:
    g = pd.read_csv(folder / "cuts.csv")
    g = g[~g["speaker"].str.startswith(INTERVIEWER)]
    g["folder"] = g["video_drive_path"].str.replace(DRIVE_PREFIX, "", regex=False).map(lambda p: str(Path(p).parent))
    g["person"] = g["speaker"].str.split(" · ").str[0]
    return g


def overlaps(folder, a, b, g: pd.DataFrame) -> pd.Series:
    return (g["folder"] == folder) & (g["source_start_s"] < b) & (g["source_end_s"] > a)


def score_plan(plan: dict, g: pd.DataFrame, cands: list[dict]) -> dict:
    clips = plan["clips"]
    hit = [overlaps(c["folder"], c["t_start"], c["t_end"], g).any() for c in clips]
    covered = pd.Series(False, index=g.index)
    for c in clips:
        covered |= overlaps(c["folder"], c["t_start"], c["t_end"], g)
    reachable = pd.Series(False, index=g.index)       # gold answers that were among the candidates at all
    for c in cands:
        reachable |= overlaps(c["folder"], c["t0"][0], c["t1"][-1], g)
    secs = sum(c["t_end"] - c["t_start"] for c in clips)
    return {"clips": len(clips), "seconds": round(secs), "clips_in_gold": sum(hit),
            "precision_lb": round(sum(hit) / len(clips), 2) if clips else 0.0,
            "gold_answers": len(g), "gold_in_candidates": int(reachable.sum()),
            "gold_found": int(covered.sum()), "recall": round(covered.sum() / len(g), 2),
            "people_found": g.loc[covered, "person"].nunique(), "gold_people": g["person"].nunique()}


# ------------------------------------------------------------------ test B: hand-reranked points
def rerank_cases(rerank_dir: Path, sents: pd.DataFrame) -> list[dict]:
    import central_points as CP

    cases = []
    for f in sorted(rerank_dir.glob("*/rerank.csv")):
        d = pd.read_csv(f)
        if "from_point" in d:
            d = d[d["from_point"].isna()]       # only the point's own candidates
        point = next((p for p in CP.DEFAULT_POINTS if CP.folder_name(p) == f.parent.name), None)
        if point is None:
            continue
        question = f"{point}: {CP.DEFAULT_POINTS[point]}"
        for _, r in d.iterrows():
            folder = str(Path(r["video_drive_path"].replace(DRIVE_PREFIX, "")).parent)
            s = sents[(sents["folder"] == folder) & (sents["v0"] < r["end_s"]) & (sents["v1"] > r["start_s"])
                      & ~sents["is_filler"]].sort_values("v0")
            if s.empty:
                continue
            cases.append({"point": point, "question": question, "speaker": r["speaker"],
                          "lines": s["text"].tolist(), "human_keep": r["kept"] == "yes",
                          "human_total": r["rerank_total"], "similarity": r["similarity_score"]})
    return cases


def rerank_test(llm, cases: list[dict], log, reranker=None) -> tuple[dict, list[dict]]:
    rows = []
    for i, c in enumerate(cases, 1):
        if reranker is not None:
            rows.append({**c, "model_keep": None, "model_total": reranker.score(c["question"], [" ".join(c["lines"])])[0]})
        elif llm.provider == "none":
            rows.append({**c, "model_keep": None, "model_total": c["similarity"]})
        else:
            j = judge(llm, c["question"], c)
            rows.append({**c, "model_keep": j["keep"], "model_total": sum(j[s] for s in SCORES),
                         "reason": j.get("reason", "")})
        if reranker is None and llm.provider != "none" and (i % 25 == 0 or i == len(cases)):
            log(f"    {llm.name}: rerank test {i}/{len(cases)}")
    d = pd.DataFrame(rows)
    out = {"cases": len(d), "corr_with_human_score": round(d["model_total"].rank().corr(d["human_total"].rank()), 2)}
    if reranker is not None or llm.provider == "none":
        # a score alone (similarity / reranker), keeping the same number as the person did
        n = int(d["human_keep"].sum())
        d["model_keep"] = d["model_total"].rank(ascending=False, method="first") <= n
    tp = int((d["model_keep"] & d["human_keep"]).sum())
    out.update(model_kept=int(d["model_keep"].sum()), human_kept=int(d["human_keep"].sum()), both_kept=tp,
               agreement=round((d["model_keep"] == d["human_keep"]).mean(), 2),
               keep_precision=round(tp / max(1, d["model_keep"].sum()), 2),
               keep_recall=round(tp / max(1, d["human_keep"].sum()), 2))
    return out, [{k: v for k, v in r.items() if k != "lines"} for r in rows]


# ------------------------------------------------------------------ main
def md_table(df: pd.DataFrame, index: bool = True) -> str:
    """A Markdown table (no extra dependency)."""
    d = df.reset_index() if index else df
    cells = [[str(c) for c in d.columns]] + [["" if pd.isna(v) else str(v) for v in row] for row in d.itertuples(index=False)]
    lines = ["| " + " | ".join(r) + " |" for r in cells]
    return "\n".join([lines[0], "|" + "---|" * len(d.columns)] + lines[1:])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["none", "ollama:llama3.1:8b", "ollama:qwen2.5:7b"])
    ap.add_argument("--questions", nargs="*", help="questions (default: from --gold-dir folder names)")
    ap.add_argument("--gold-dir", help="folders with cuts.csv from hand-made videos (test A)")
    ap.add_argument("--rerank-dir", help="folders with rerank.csv from hand-reranked points (test B)")
    ap.add_argument("--k", type=int, default=50, help="candidates per question")
    ap.add_argument("--clips", type=int, default=12, help="max answers in a video")
    ap.add_argument("--judge-top", type=int, default=15, help="reranker+LLM: how many reranked candidates the LLM judges")
    ap.add_argument("--all-content", action="store_true", help="also search lessons, meetings etc.")
    ap.add_argument("--qdrant-path", help="a copy of the index folder (when the dashboard has it open)")
    ap.add_argument("--out", help="output folder (default: outputs/llm-compare/<date-time>)")
    a = ap.parse_args()

    def log(m):
        print(f"{datetime.now():%H:%M:%S}  {m}", flush=True)

    out = Path(a.out) if a.out else REPO / "outputs" / "llm-compare" / f"{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    chunks, sents = load_data()
    gold_dirs = sorted(p for p in Path(a.gold_dir).iterdir() if (p / "cuts.csv").exists()) if a.gold_dir else []
    questions = a.questions or [re.sub(r"^\d+\s+", "", p.name).rstrip("?") + "?" for p in gold_dirs]
    gold = {q: load_gold(p) for q, p in zip(questions, gold_dirs)} if gold_dirs and not a.questions else {}
    cands = {q: candidates(q, chunks, sents, a.k, not a.all_content, a.qdrant_path) for q in questions}
    log(f"{len(questions)} question(s), {a.k} candidates each; models: {', '.join(a.models)}")
    cases = rerank_cases(Path(a.rerank_dir), sents) if a.rerank_dir else []
    if cases:
        log(f"Rerank test: {len(cases)} hand-judged candidates")

    results, judged, test_b = [], [], []
    for spec in a.models:
        try:
            reranker = None
            if spec.startswith("reranker:"):
                rr, _, rest = spec[len("reranker:"):].partition("+")
                reranker = Reranker(rr)
                spec = rest or "none"
            llm = get_llm(spec)
        except Exception as exc:  # noqa: BLE001
            log(f"SKIP {spec}: {exc}")
            continue
        log(f"=== {a.models[a.models.index(spec)] if spec in a.models else spec}")
        started = time.time()
        for q in questions:
            plan = plan_for(llm, q, cands[q], a.clips, log, reranker=reranker, judge_top=a.judge_top)
            llm.name_for_report = plan["model"]
            folder = out / "plans" / re.sub(r"[^\w.-]+", "_", plan["model"])
            folder.mkdir(parents=True, exist_ok=True)
            (folder / (re.sub(r"[^\w]+", "_", q)[:60] + ".json")).write_text(json.dumps(
                {**plan, "clips": [{k: v for k, v in c.items() if k not in ("lines", "t0", "t1")} for c in plan["clips"]]},
                indent=2, default=str))
            row = {"model": plan["model"], "question": q, "title": plan["title"]}
            if q in gold:
                row.update(score_plan(plan, gold[q], cands[q]))
            results.append(row)
            for cid, j in plan["judgments"].items():
                judged.append({"model": plan["model"], "question": q, "candidate": cid, **j})
            log(f"  {q[:50]}: {len(plan['clips'])} clips" + (f", {row.get('clips_in_gold')} hand-picked, "
                                                             f"recall {row.get('recall')}" if q in gold else ""))
        label = llm.name_for_report
        if cases and not (reranker is not None and llm.provider != "none"):   # reranker+LLM: same as its parts
            summary, rows = rerank_test(llm, cases, log, reranker=reranker)
            test_b.append({"model": label, **summary})
            judged += [{"model": label, "test": "rerank", **r} for r in rows]
        u = llm.usage
        for r in results:
            if r["model"] == label:
                r.update(llm_calls=u.calls, json_failures=u.failures, minutes=round((time.time() - started) / 60, 1),
                         tokens_in=u.tokens_in, tokens_out=u.tokens_out)

    res = pd.DataFrame(results)
    res.to_csv(out / "results.csv", index=False)
    pd.DataFrame(judged).to_csv(out / "judgments.csv", index=False)
    tb = pd.DataFrame(test_b)
    if not tb.empty:
        tb.to_csv(out / "rerank_test.csv", index=False)
    report = ["# LLM comparison", "", f"{datetime.now():%Y-%m-%d %H:%M}, {a.k} candidates per question, "
              f"{'all content' if a.all_content else 'interviews only'}, up to {a.clips} answers per video.", ""]
    if gold:
        cols = ["clips", "clips_in_gold", "precision_lb", "gold_found", "gold_answers", "gold_in_candidates", "people_found", "gold_people", "seconds"]
        tot = res.groupby("model", sort=False)[[c for c in cols if c in res]].sum()
        tot["precision_lb"] = (tot["clips_in_gold"] / tot["clips"]).round(2)
        tot["recall"] = (tot["gold_found"] / tot["gold_answers"]).round(2)
        per = res.groupby("model", sort=False)[["llm_calls", "json_failures", "minutes"]].first() \
            if "llm_calls" in res else pd.DataFrame()
        report += ["## Test A: hand-made videos (all questions together)", "", md_table(tot.join(per)), ""]
        report += ["## Per question", "", md_table(res.drop(columns=[c for c in ("tokens_in", "tokens_out") if c in res]), index=False), ""]
    if not tb.empty:
        report += ["## Test B: same keep/drop as the person?", "", md_table(tb, index=False), ""]
    (out / "report.md").write_text("\n".join(report))
    print("\n".join(report))
    log(f"Saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
