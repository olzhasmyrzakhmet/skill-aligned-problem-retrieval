"""Build demo/demo.html from the current production list by default (rerank_final, D1-only).

python -m bank.build_demo [--featured 50] [--none 10] [--rerank data/bank/rerank_final.parquet]

Embeds the index for every query (compact JSON) and crops as images for the featured queries and their shown results.
Other problems load the page image from the public S3 URL and crop it with CSS from the bbox; if that fails, a note shows.
UI text is English, problem content is Korean. No external scripts or fonts. The page must stay under 16 MB.
"""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

import polars as pl
from PIL import Image

from bank.answer import build_index, display
from bank.fetch import BANK
from pilot import config as C

ROOT = C.ROOT
OUT = ROOT / "demo" / "demo.html"
OUT_DT = ROOT / "demo" / "demo_dt.html"
OUT_H = ROOT / "demo" / "demo_h.html"
MAX_BYTES = 16 * 1024 * 1024
CAP_SIMILAR, CAP_TEMPLATE = 5, 3  # results kept per query in the embedded index; similar = 5, the length every evaluation judged (deviation 100)
SHOW_EMBED_SIMILAR, SHOW_EMBED_TEMPLATE = 5, 2  # results whose crops are embedded for a featured query
EMBED_W = 560
SEMESTERS = ["중1-1", "중1-2", "중2-1", "중2-2", "중3-1", "중3-2"]


def h(x: str, seed: int = 0) -> str:
    return hashlib.sha256(f"demo|{seed}|{x}".encode()).hexdigest()


def cap(d: dict, similar: int = CAP_SIMILAR, template: int = CAP_TEMPLATE) -> dict:
    return d | {"similar": d["similar"][:similar], "same_template": d["same_template"][:template]}


def select_featured(disp: dict[str, dict], sem: dict[str, str], have: set[str], n: int = 50, n_none: int = 10, seed: int = 0,
                    fig: set[str] | None = None, n_fig: int = 0, min_grade: int = 3) -> list[str]:
    """n queries spread over semesters: no-analog ones (up to n_none) and ones with a very similar (grade 3) result.
    Needs the query crop and the crops of the results that will be embedded."""
    def ok(q: str) -> bool:
        d = cap(disp[q], SHOW_EMBED_SIMILAR, SHOW_EMBED_TEMPLATE)
        return q in have and all(c["cid"] in have for c in d["similar"] + d["same_template"])

    def spread(pool: list[str], k: int) -> list[str]:
        by: dict[str, list[str]] = {s: sorted(p for p in pool if sem.get(p) == s) for s in SEMESTERS}
        for s in by:
            by[s].sort(key=lambda p: h(p, seed))
        out: list[str] = []
        while len(out) < k and any(by.values()):
            for s in SEMESTERS:
                if by[s] and len(out) < k:
                    out.append(by[s].pop(0))
        return out

    fig = fig or set()
    none = spread([q for q, d in disp.items() if d["no_analog"] and q in have], n_none)
    pool = [q for q, d in disp.items() if not d["no_analog"] and any(c["grade"] >= min_grade for c in d["similar"]) and ok(q)]
    with_fig = spread([q for q in pool if q in fig], min(n_fig, n - len(none)))
    rest = spread([q for q in pool if q not in set(with_fig)], n - len(none) - len(with_fig))
    return with_fig + rest + none


def shrink(webp_bytes: bytes, width: int = EMBED_W, quality: int = 70) -> bytes:
    im = Image.open(io.BytesIO(webp_bytes)).convert("RGB")
    if im.width > width:
        im = im.resize((width, max(1, round(im.height * width / im.width))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=quality, method=6)
    return buf.getvalue()


def data_uri(b: bytes) -> str:
    return "data:image/webp;base64," + base64.b64encode(b).decode()


def pack(items: pl.DataFrame, disp: dict[str, dict], feat: list[str], page_w: dict[str, int], page_h: dict[str, int] | None = None,
         fig: set[str] | None = None) -> tuple[dict, dict[str, int]]:
    """Compact JSON-able index of the searchable items (those in disp). Item row: [semester, workbook, number, page, x1, y1, x2, y2,
    pageW, unit, has_figure]; the box is clamped to the page like the crops are. Result per query index:
    [idea, [[cand, grade]...] similar, [[cand, grade]...] same template, no_analog 0/1]."""
    wbs: list[list[str]] = []
    wb_ix: dict[str, int] = {}
    rows, pos = [], {}
    units: list[str] = []
    fig = fig or set()
    for k, r in enumerate(items.filter(pl.col("id").is_in(list(disp))).iter_rows(named=True)):
        if r["workbookId"] not in wb_ix:
            wb_ix[r["workbookId"]] = len(wbs)
            wbs.append([r["workbookId"], r["inst"]])
        if r["minorUnit"] not in units:
            units.append(r["minorUnit"])
        pw, ph = page_w.get(r["id"], 0), (page_h or {}).get(r["id"], 0)
        x2, y2 = (min(r["x2"], pw) if pw else r["x2"]), (min(r["y2"], ph) if ph else r["y2"])
        rows.append([SEMESTERS.index(r["majorUnit"]), wb_ix[r["workbookId"]], r["number"], r["page"], max(0, r["x1"]), max(0, r["y1"]), x2, y2,
                     pw, units.index(r["minorUnit"]), int(r["id"] in fig)])
        pos[r["id"]] = k
    fset = set(feat)
    res = {}
    for q, d in disp.items():
        if q not in pos:
            continue
        n_tpl = len(d["same_template"])
        d = cap(d, SHOW_EMBED_SIMILAR, SHOW_EMBED_TEMPLATE) if q in fset else cap(d)
        res[pos[q]] = [d["idea"], [[pos[c["cid"]], c["grade"]] for c in d["similar"] if c["cid"] in pos],
                       [[pos[c["cid"]], c["grade"]] for c in d["same_template"] if c["cid"] in pos], int(d["no_analog"]), n_tpl]
    return {"sem": SEMESTERS, "wb": wbs, "units": units, "items": rows, "res": res, "featured": [pos[q] for q in feat if q in pos]}, pos


def dna_block(pos: dict[str, int]) -> dict[str, list]:
    """{item index: [decisive move, surface, answer checked 0/1]} from data/bank/dna/dna.parquet (answer_ok True only; False and None show nothing)."""
    d = pl.read_parquet(BANK / "dna" / "dna.parquet").select("id", "move", "surface", "answer_ok")
    return {str(pos[r["id"]]): [r["move"], r["surface"], int(r["answer_ok"] is True)] for r in d.iter_rows(named=True) if r["id"] in pos}


def make_dt_template(t: str) -> str:
    """demo_template.html turned into the Solution-DNA page: decisive move + surface, answer-key badge, one 'Similar' group, no grade labels."""
    def sub(old: str, new: str) -> None:
        nonlocal t
        assert old in t, old[:60]
        t = t.replace(old, new, 1)

    sub("<title>Similar Problem Finder</title>", "<title>Similar Problem Finder (Solution DNA)</title>")
    sub("<h1>Similar Problem Finder</h1>", "<h1>Similar Problem Finder (Solution DNA)</h1>")
    sub(".fig{", ".chk{display:inline-block;font-size:11px;margin:4px 0 0;padding:0 8px;border-radius:99px;border:1px solid var(--g3);color:var(--g3)}\n"
                 ".surf{margin:4px 0 0;font-size:12px;color:var(--mute);overflow-wrap:anywhere}\n.fig{")
    a = t.index("function ideaBlock(k, cls) {")
    b = t.index("function card(k, grade, tpl) {")
    t = t[:a] + """function ideaBlock(k, cls) {
  const x = D.dna[k], d = el("div", cls);
  d.appendChild(el(cls === "idea" ? "b" : "i", null, "Decisive move"));
  d.appendChild(x && x[0] ? el("span", null, x[0]) : el("span", "hint", "No decisive-move line available for this problem."));
  if (x && x[1]) d.appendChild(el("div", "surf", "Surface: " + x[1]));
  if (x && x[2]) d.appendChild(el("div", "chk", "Solution checked against the answer key"));
  return d;
}
""" + t[b:]
    sub('c.appendChild(el("span", "tag " + (tpl ? "tt" : grade === 3 ? "t3" : "t2"), tpl ? "Same template" : grade === 3 ? "Very similar" : "Similar"));',
        'c.appendChild(el("span", "tag t2", "Similar"));')
    sub('  group(out, "Very similar", "Same intention and the same decisive technique (grade 3).", sim.filter(x => x[1] === 3), false);\n'
        '  group(out, "Similar", "Same intention, a different technique or setting (grade 2).", sim.filter(x => x[1] !== 3), false);',
        '  group(out, "Similar", "Problems whose decisive move matches the query\'s, at most 5.", sim, false);')
    sub("Difficulty is not available yet; results are about the idea practised, not how hard a problem is.<br>",
        "Difficulty is not shown. Each problem was solved and described once by an LLM (Claude Haiku); the decisive move and surface are its description. "
        "The badge appears only where its answer matched the answer key.<br>")
    sub("the results follow an LLM grading rubric (Claude Haiku) and were not validated by teachers. Grades can be wrong;",
        "the results follow an LLM description of each problem and were not validated by teachers. They can be wrong;")
    return t


def make_h_template(t: str) -> str:
    """DT page turned into the hybrid page (deviation 108): per-result source text (P: IDEA line, DT: DNA move) under one neutral heading, no source labels."""
    def sub(old: str, new: str) -> None:
        nonlocal t
        assert old in t, old[:60]
        t = t.replace(old, new, 1)

    sub("(Solution DNA)</title>", "(hybrid)</title>")
    sub("(Solution DNA)</h1>", "(hybrid)</h1>")
    sub("function ideaBlock(k, cls) {\n  const x = D.dna[k], d = el(\"div\", cls);", "function ideaBlock(k, cls, src) {\n  const x = D.dna[k], d = el(\"div\", cls);")
    sub('d.appendChild(x && x[0] ? el("span", null, x[0]) : el("span", "hint", "No decisive-move line available for this problem."));',
        'const line = (src === 0 && D.ideas[k]) ? D.ideas[k] : (x && x[0] ? x[0] : "");\n  d.appendChild(line ? kr("span", line) : el("span", "hint", "No decisive-move line available for this problem."));')
    sub("function card(k, grade, tpl) {", "function card(k, grade, tpl, src) {")
    sub('c.appendChild(ideaBlock(k, "cidea"));', 'c.appendChild(ideaBlock(k, "cidea", src));')
    sub("card(x[0], x[1], tpl)", "card(x[0], x[1], tpl, x[2])")
    sub("Difficulty is not shown. Each problem was solved and described once by an LLM (Claude Haiku); the decisive move and surface are its description. ",
        "Difficulty is not shown. How each list is built: it starts with the results of the production method (text-embedding neighbours reranked by Claude Haiku, "
        "template copies removed) and, if fewer than five, is filled up with results of the Solution DNA method (each problem solved and described once by Claude Haiku, "
        "scored by a small calibrated model, template copies removed by a Haiku check). ")
    return t


def h_sources(path: Path) -> dict[tuple[str, str], int]:
    d = pl.read_parquet(path).select("qid", "cid", "src")
    return {(q, c): int(s == "DT") for q, c, s in d.iter_rows()}


def stats(items: pl.DataFrame, qc: pl.DataFrame, ocr: pl.DataFrame, disp: dict) -> dict:
    """Why not every problem is searchable: no page image, or OCR shorter than rerank.MIN_CHARS (a fragment)."""
    from bank.rerank import MIN_CHARS
    miss = items.filter(~pl.col("id").is_in(list(disp))).join(qc.select("id", "page_missing"), on="id", how="left").join(
        ocr.select("id", "n_chars"), on="id", how="left")
    no_image = int(miss["page_missing"].fill_null(False).sum())
    short = int((~miss["page_missing"].fill_null(False) & (miss["n_chars"].fill_null(0) < MIN_CHARS)).sum())
    return {"total": items.height, "searchable": len(disp), "no_image": no_image, "short_text": short, "min_chars": MIN_CHARS,
            "other": miss.height - no_image - short}


def parse_args(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--featured", type=int, default=50)
    ap.add_argument("--none", type=int, default=10)
    ap.add_argument("--figures", type=int, default=15, help="featured good queries that have a figure")
    ap.add_argument("--rerank", type=Path, default=None,
                    help="rerank parquet to build from; any other file (e.g. data/bank/rerank_final.parquet) also hides the same-template section behind a count note")
    ap.add_argument("--d1-only", action="store_true", help="deviation 98: ignore the `weak` column of rerank_final.parquet")
    ap.add_argument("--dt", action="store_true", help="deviation 107: build demo/demo_dt.html from data/bank/rerank_dt.parquet (Solution DNA + T2): "
                    "decisive move + surface per problem, one 'Similar' group, no grades, answer-key badge where answer_ok")
    ap.add_argument("--h", action="store_true", help="deviation 108: build demo/demo_h.html from data/bank/rerank_h.parquet (production list filled up with Solution DNA results)")
    a = ap.parse_args(argv)
    if a.rerank is None:
        a.rerank, a.d1_only = BANK / "rerank_final.parquet", True
    if a.h:
        a.dt, a.rerank, a.d1_only = True, BANK / "rerank_h.parquet", False
    elif a.dt:
        a.rerank, a.d1_only = BANK / "rerank_dt.parquet", True
    return a


def main() -> None:
    a = parse_args()
    items = pl.read_parquet(BANK / "items.parquet").filter(pl.col("x1").is_not_null())
    qc = pl.read_parquet(BANK / "crop_qc.parquet")
    page_w, page_h = dict(qc.select("id", "w").iter_rows()), dict(qc.select("id", "h").iter_rows())
    figs = set(pl.read_parquet(BANK / "figures.parquet").filter(pl.col("has_figure"))["id"])
    ocr = pl.read_parquet(BANK / "ocr_prob.parquet")
    disp = {q: display(rows, a.d1_only) for q, rows in build_index(pl.read_parquet(a.rerank)).items()}
    sem = dict(items.select("id", "majorUnit").iter_rows())
    have = {p.stem for p in (BANK / "crops").glob("*.webp")}
    feat = select_featured(disp, sem, have, a.featured, a.none, fig=figs, n_fig=a.figures, min_grade=2 if a.dt else 3)
    data, pos = pack(items, disp, feat, page_w, page_h, figs)
    data["stats"] = stats(items, qc, ocr, disp)
    data["hide_tpl"] = int(a.rerank != BANK / "rerank.parquet")
    if a.dt:
        data["dna"] = dna_block(pos)
    if a.h:
        src = h_sources(a.rerank)
        inv = {v: k for k, v in pos.items()}
        for qi, v in data["res"].items():
            v[1] = [[c, g, src.get((inv[qi], inv[c]), 1)] for c, g in v[1]]
        data["ideas"] = {str(pos[q]): i for q, i in pl.read_parquet(BANK / "rerank_final.parquet").group_by("qid").agg(pl.col("idea").first()).iter_rows() if q in pos}
    need = set()
    for q in feat:
        d = cap(disp[q], SHOW_EMBED_SIMILAR, SHOW_EMBED_TEMPLATE)
        need |= {q} | {c["cid"] for c in d["similar"] + d["same_template"]}
    data["img"] = {str(pos[i]): data_uri(shrink((BANK / "crops" / f"{i}.webp").read_bytes())) for i in sorted(need) if i in pos}
    html = (H_TEMPLATE if a.h else DT_TEMPLATE if a.dt else TEMPLATE).replace("/*DATA*/", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    out_path = OUT_H if a.h else OUT_DT if a.dt else OUT
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    size = out_path.stat().st_size
    n_none = sum(disp[q]["no_analog"] for q in feat)
    print(f"{out_path} {size / 1e6:.2f} MB; queries {len(data['res'])}, featured {len(feat)} (no-analog {n_none}), embedded crops {len(data['img'])}")
    assert size < MAX_BYTES, "demo.html is over 16 MB"
    st = data["stats"]
    print(f"stats {st}; featured semesters {sorted({data['items'][k][0] for k in data['featured']})}; with figure {sum(data['items'][k][10] for k in data['featured'])}")
    assert st["other"] == 0, "unexplained non-searchable items"
    assert len(feat) >= 10 and n_none >= 1, "need >= 10 featured and >= 1 no-analog featured"


TEMPLATE = Path(__file__).with_name("demo_template.html").read_text(encoding="utf-8")
DT_TEMPLATE = make_dt_template(TEMPLATE)
H_TEMPLATE = make_h_template(DT_TEMPLATE)

if __name__ == "__main__":
    main()
