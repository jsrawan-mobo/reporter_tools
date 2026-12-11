"""A map of the search index: every chunk as a dot, similar chunks close together.

    poetry run python src/embeddings/visualize.py
    poetry run python src/embeddings/visualize.py --query "hope for the future" --query "leaving home"
    poetry run python src/embeddings/visualize.py --method pca --out outputs/embedding-map.html

Reads every vector and its details from the Qdrant index, flattens the 768 dimensions to 2 (t-SNE by default,
or PCA), and writes one self-contained HTML file (no internet needed) to open in a browser:
  - colour the dots by content type, collection, role, speaker, theme or video
  - hover a dot for its speaker, video, time and text; click a legend entry to hide or show it
  - each --query is marked with a star, and its top --top results are ringed

Safe to run while the dashboard is open: it reads a copy of the index folder, never the index itself.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import config as C  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
COLOR_BY = ["content_type", "collection", "role", "speaker", "theme", "video_id"]
HOVER = ["title", "speaker", "role", "collection", "content_type", "start_hms", "source_file"]


# ---- read the index ---------------------------------------------------------------------------------------------

def load_points(url: str | None, path: Path, collection: str):
    """(vectors, payloads) for every point. A local index is copied first, so the dashboard's lock doesn't matter."""
    tmp = None
    if url:
        client = QdrantClient(url=url, api_key=C.QDRANT_API_KEY)
    else:
        if not path.exists():
            raise SystemExit(f"No search index at {path}. Build it first: ./build-search-index.sh")
        tmp = Path(tempfile.mkdtemp(prefix="qdrant-copy-"))
        shutil.copytree(path, tmp / "q", ignore=shutil.ignore_patterns(".lock"))
        client = QdrantClient(path=str(tmp / "q"))
    try:
        if not client.collection_exists(collection):
            raise SystemExit(f"Collection '{collection}' not found in the index.")
        vectors, payloads, offset = [], [], None
        while True:
            points, offset = client.scroll(collection, limit=1000, offset=offset, with_vectors=True, with_payload=True)
            for p in points:
                vectors.append(p.vector)
                payloads.append(p.payload or {})
            if offset is None:
                break
    finally:
        client.close()
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    if not vectors:
        raise SystemExit("The index is empty. Build it first: ./build-search-index.sh")
    return np.asarray(vectors, dtype=np.float32), payloads


# ---- 768 dimensions -> 2 ----------------------------------------------------------------------------------------

def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def pca(x: np.ndarray, k: int = 2) -> np.ndarray:
    x = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:k].T


def tsne(x: np.ndarray, perplexity: float = 30.0, iters: int = 1000, seed: int = 7, log=print) -> np.ndarray:
    """Exact t-SNE (van der Maaten 2008) in numpy: fine for a few thousand points."""
    n = len(x)
    perplexity = min(perplexity, (n - 1) / 3)
    x = pca(x, min(50, x.shape[1], n))
    d = np.square(x[:, None, :] - x[None, :, :]).sum(-1)

    # P: Gaussian neighbour probabilities, each row's width found by binary search to match the perplexity
    p = np.zeros((n, n))
    target = np.log(perplexity)
    for i in range(n):
        lo, hi, beta = 0.0, np.inf, 1.0
        di = np.delete(d[i], i)
        for _ in range(50):
            w = np.exp(-(di - di.min()) * beta)
            s = w.sum()
            h = np.log(s) + beta * ((di - di.min()) * w).sum() / s
            if abs(h - target) < 1e-5:
                break
            if h > target:
                lo, beta = beta, beta * 2 if hi == np.inf else (beta + hi) / 2
            else:
                hi, beta = beta, (beta + lo) / 2
        p[i, np.arange(n) != i] = w / s
    p = (p + p.T) / (2 * n)
    p = np.maximum(p, 1e-12)

    rng = np.random.default_rng(seed)
    y = pca(x, 2)
    y = y / (y[:, 0].std() + 1e-12) * 1e-4 + rng.normal(0, 1e-6, y.shape)
    velocity, gains = np.zeros_like(y), np.ones_like(y)
    for it in range(iters):
        exaggeration = 12.0 if it < 250 else 1.0
        momentum = 0.5 if it < 250 else 0.8
        num = 1.0 / (1.0 + np.square(y[:, None, :] - y[None, :, :]).sum(-1))
        np.fill_diagonal(num, 0.0)
        q = np.maximum(num / num.sum(), 1e-12)
        pq = (exaggeration * p - q) * num
        grad = 4.0 * ((np.diag(pq.sum(1)) - pq) @ y)
        gains = np.where(np.sign(grad) != np.sign(velocity), gains + 0.2, gains * 0.8).clip(0.01)
        velocity = momentum * velocity - 200.0 * gains * grad
        y = y + velocity
        y -= y.mean(axis=0)
        if log and (it + 1) % 250 == 0:
            kl = (p * np.log(p / q)).sum()
            log(f"  t-SNE {it + 1}/{iters}  (KL {kl:.3f})")
    return y


def reduce(x: np.ndarray, method: str, log=print) -> np.ndarray:
    x = normalize(x)          # cosine similarity, like the search
    if method == "pca":
        return pca(x, 2)
    if method == "umap":
        try:
            import umap  # optional: poetry add umap-learn
        except ImportError:
            raise SystemExit("UMAP isn't installed (poetry add umap-learn). Use --method tsne or pca.")
        return umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=7).fit_transform(x)
    with np.errstate(all="ignore"):   # macOS Accelerate BLAS raises false matmul warnings; results are checked below
        y = tsne(x, log=log)
    if not np.isfinite(y).all():
        raise SystemExit("t-SNE failed (non-finite values). Try --method pca.")
    return y


# ---- details per dot --------------------------------------------------------------------------------------------

def clean(value) -> str:
    s = "" if value is None else str(value)
    return "" if s in ("None", "nan", "[]") else s


def first_theme(value) -> str:
    if isinstance(value, list):
        return value[0] if value else ""
    s = clean(value).strip("[]").split(",")[0].strip().strip("'\"")
    return s


def category(payload: dict, field: str) -> str:
    value = first_theme(payload.get("themes")) if field == "theme" else clean(payload.get(field))
    return value or "(none)"


# ---- the HTML page ----------------------------------------------------------------------------------------------

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Embedding map</title>
<style>
 body{margin:0;font:13px/1.4 -apple-system,system-ui,sans-serif;color:#222;display:flex;height:100vh}
 #side{width:300px;padding:12px;overflow:auto;border-right:1px solid #ddd;box-sizing:border-box}
 #main{flex:1;position:relative}
 canvas{width:100%;height:100%;display:block}
 h1{font-size:15px;margin:0 0 4px} .muted{color:#777;font-size:12px}
 label{display:block;margin:10px 0 4px;font-weight:600}
 select,input{width:100%;box-sizing:border-box;padding:4px}
 .item{display:flex;align-items:center;gap:6px;cursor:pointer;padding:1px 0;user-select:none}
 .item.off{opacity:.3} .sw{width:11px;height:11px;border-radius:50%;flex:none}
 .q{margin:4px 0;padding:4px 6px;background:#f5f5f5;border-radius:4px;cursor:pointer}
 .q.on{background:#ffe9a8}
 #tip{position:absolute;pointer-events:none;background:#fff;border:1px solid #bbb;border-radius:4px;
      padding:6px 8px;max-width:420px;box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;font-size:12px}
 #tip b{font-size:13px}
</style></head><body>
<div id="side">
 <h1>Embedding map</h1>
 <div class="muted" id="info"></div>
 <label>Colour by</label><select id="colorby"></select>
 <label>Find text</label><input id="find" placeholder="word in the text, speaker or title">
 <div id="queries"></div>
 <label>Legend <span class="muted">(click to hide / show)</span></label><div id="legend"></div>
</div>
<div id="main"><canvas id="c"></canvas><div id="tip"></div></div>
<script>
const D = __DATA__;
const PAL = ["#4e79a7","#f28e2b","#e15759","#76b7b2","#59a14f","#edc948","#b07aa1","#ff9da7","#9c755f","#bab0ac",
  "#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f","#bcbd22","#17becf"];
const cv = document.getElementById("c"), ctx = cv.getContext("2d"), tip = document.getElementById("tip");
let colorBy = D.color_by[0], hidden = new Set(), find = "", activeQ = -1, view = null, hover = -1;
document.getElementById("info").textContent = D.points.length + " chunks · " + D.method + " · " + D.made;
const sel = document.getElementById("colorby");
D.color_by.forEach(f => sel.add(new Option(f, f)));
sel.onchange = () => { colorBy = sel.value; hidden.clear(); legend(); draw(); };
document.getElementById("find").oninput = e => { find = e.target.value.toLowerCase(); draw(); };

function cats() {
  const n = {}; D.points.forEach(p => n[p.c[colorBy]] = (n[p.c[colorBy]] || 0) + 1);
  return Object.entries(n).sort((a, b) => b[1] - a[1]);
}
let colorOf = {};
function legend() {
  const el = document.getElementById("legend"); el.innerHTML = ""; colorOf = {};
  cats().forEach(([k, n], i) => {
    colorOf[k] = i < PAL.length ? PAL[i] : "#ccc";
    const d = document.createElement("div"); d.className = "item" + (hidden.has(k) ? " off" : "");
    d.innerHTML = `<span class="sw" style="background:${colorOf[k]}"></span><span></span>`;
    d.lastChild.textContent = `${k} (${n})`;
    d.onclick = () => { hidden.has(k) ? hidden.delete(k) : hidden.add(k); legend(); draw(); };
    el.appendChild(d);
  });
}
function queriesList() {
  const el = document.getElementById("queries"); if (!D.queries.length) return;
  el.innerHTML = '<label>Questions <span class="muted">(click to ring its top results)</span></label>';
  D.queries.forEach((q, i) => {
    const d = document.createElement("div"); d.className = "q" + (i === activeQ ? " on" : "");
    d.textContent = "★ " + q.text;
    d.onclick = () => { activeQ = activeQ === i ? -1 : i; queriesList(); draw(); };
    el.appendChild(d);
  });
}
function fit() {
  const r = cv.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  cv.width = r.width * dpr; cv.height = r.height * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const all = D.points.map(p => p.xy).concat(D.queries.map(q => q.xy));
  const xs = all.map(a => a[0]), ys = all.map(a => a[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), pad = 30;
  const s = Math.min((r.width - 2 * pad) / (x1 - x0 || 1), (r.height - 2 * pad) / (y1 - y0 || 1));
  view = { s, ox: pad + (r.width - 2 * pad - s * (x1 - x0)) / 2 - s * x0, oy: pad + (r.height - 2 * pad - s * (y1 - y0)) / 2 - s * y0 };
}
const sx = a => view.ox + view.s * a[0], sy = a => view.oy + view.s * a[1];
const visible = p => !hidden.has(p.c[colorBy]);
const matches = p => !find || (p.text + " " + p.h.speaker + " " + p.h.title).toLowerCase().includes(find);
function draw() {
  const r = cv.getBoundingClientRect(); ctx.clearRect(0, 0, r.width, r.height);
  const ring = activeQ >= 0 ? new Set(D.queries[activeQ].top) : null;
  D.points.forEach((p, i) => {
    if (!visible(p)) return;
    const dim = (find && !matches(p)) || (ring && !ring.has(i));
    ctx.globalAlpha = dim ? 0.12 : 0.85; ctx.fillStyle = colorOf[p.c[colorBy]];
    ctx.beginPath(); ctx.arc(sx(p.xy), sy(p.xy), i === hover ? 6 : 3.5, 0, 7); ctx.fill();
  });
  ctx.globalAlpha = 1;
  if (ring) D.queries[activeQ].top.forEach((i, rank) => {
    const p = D.points[i]; if (!visible(p)) return;
    ctx.strokeStyle = "#000"; ctx.lineWidth = rank < 10 ? 2 : 1;
    ctx.beginPath(); ctx.arc(sx(p.xy), sy(p.xy), 6, 0, 7); ctx.stroke();
  });
  D.queries.forEach((q, i) => {
    if (activeQ >= 0 && i !== activeQ) return;
    star(sx(q.xy), sy(q.xy)); ctx.fillStyle = "#000"; ctx.font = "bold 12px system-ui";
    ctx.fillText(q.text, sx(q.xy) + 10, sy(q.xy) - 8);
  });
}
function star(x, y) {
  ctx.beginPath();
  for (let k = 0; k < 10; k++) { const a = Math.PI / 5 * k - Math.PI / 2, rr = k % 2 ? 4 : 10; ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); }
  ctx.closePath(); ctx.fillStyle = "#ffcc00"; ctx.fill(); ctx.strokeStyle = "#000"; ctx.lineWidth = 1.5; ctx.stroke();
}
cv.onmousemove = e => {
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  let best = -1, bd = 64;
  D.points.forEach((p, i) => { if (!visible(p)) return; const d = (sx(p.xy) - mx) ** 2 + (sy(p.xy) - my) ** 2; if (d < bd) { bd = d; best = i; } });
  if (best !== hover) { hover = best; draw(); }
  if (best < 0) { tip.style.display = "none"; return; }
  const p = D.points[best], h = p.h;
  let rank = "";
  if (activeQ >= 0) { const k = D.queries[activeQ].top.indexOf(best); if (k >= 0) rank = ` · result #${k + 1}`; }
  tip.innerHTML = "<b></b><div class='muted'></div><div></div>";
  tip.children[0].textContent = (h.speaker || h.title || "") + (h.start_hms ? "  @ " + h.start_hms : "") + rank;
  tip.children[1].textContent = [h.role, h.collection, h.content_type, h.source_file].filter(Boolean).join(" · ");
  tip.children[2].textContent = p.text;
  tip.style.display = "block";
  tip.style.left = Math.min(mx + 14, r.width - 430) + "px"; tip.style.top = Math.min(my + 14, r.height - tip.offsetHeight - 6) + "px";
};
cv.onmouseleave = () => { tip.style.display = "none"; hover = -1; draw(); };
onresize = () => { fit(); draw(); };
legend(); queriesList(); fit(); draw();
</script></body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", action="append", default=[], help="a question to place on the map (repeatable)")
    ap.add_argument("--top", type=int, default=50, help="results to ring for each --query (default 50)")
    ap.add_argument("--method", choices=["tsne", "pca", "umap"], default="tsne",
                    help="tsne (default: clearest clusters), pca (fast, linear), umap (needs umap-learn)")
    ap.add_argument("--interviews-only", action="store_true", help="only chunks whose content_type is interview")
    ap.add_argument("--out", help="HTML file (default: outputs/embedding-map/<date-time>.html)")
    ap.add_argument("--url", help="Qdrant server URL (default: the local index folder)")
    ap.add_argument("--qdrant-path", default=str(C.QDRANT_PATH), help="local index folder (it is copied, not opened)")
    ap.add_argument("--collection", default=C.COLLECTION)
    ap.add_argument("--no-open", action="store_true", help="don't open the page in a browser")
    a = ap.parse_args()

    print(f"Reading the index ({a.url or a.qdrant_path}) ...")
    vectors, payloads = load_points(a.url or C.QDRANT_URL, Path(a.qdrant_path).expanduser(), a.collection)
    if a.interviews_only:
        keep = [i for i, p in enumerate(payloads) if clean(p.get("content_type")) == "interview"]
        vectors, payloads = vectors[keep], [payloads[i] for i in keep]
        if not keep:
            raise SystemExit("No chunks have content_type 'interview'.")
    print(f"{len(payloads)} chunks, {vectors.shape[1]} dimensions")

    queries = []
    if a.query:
        from embedder import Embedder

        print(f"Embedding {len(a.query)} question(s) with {C.MODEL} ...")
        qv = Embedder().embed_query_batch(a.query)
        sims = normalize(np.asarray(qv, dtype=np.float32)) @ normalize(vectors).T
        for text, row in zip(a.query, sims):
            queries.append({"text": text, "top": [int(i) for i in np.argsort(-row)[: a.top]]})
        vectors = np.vstack([vectors, np.asarray(qv, dtype=np.float32)])   # placed on the map with the chunks

    print(f"Flattening to 2D with {a.method} ...")
    xy = reduce(vectors, a.method)
    xy = (xy - xy.mean(axis=0)) / (xy.std(axis=0).max() or 1)
    xy[:, 1] *= -1     # canvas y grows downward
    n = len(payloads)
    for q, pos in zip(queries, xy[n:]):
        q["xy"] = [round(float(pos[0]), 4), round(float(pos[1]), 4)]

    points = [{
        "xy": [round(float(x), 4), round(float(y), 4)],
        "c": {f: category(p, f) for f in COLOR_BY},
        "h": {f: clean(p.get(f)) for f in HOVER},
        "text": clean(p.get("text"))[:600],
    } for p, (x, y) in zip(payloads, xy[:n])]

    data = {"points": points, "queries": queries, "color_by": COLOR_BY, "method": a.method,
            "made": datetime.now().strftime("%Y-%m-%d %H:%M")}
    out = Path(a.out).expanduser() if a.out else REPO / "outputs" / "embedding-map" / f"{datetime.now():%Y%m%d-%H%M}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    print(f"Saved {out}  (contains transcript text: keep it out of git)")
    if not a.no_open:
        webbrowser.open(out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
