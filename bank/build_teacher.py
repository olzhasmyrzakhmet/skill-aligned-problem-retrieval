"""Blind teacher-review page and its scorer.

python -m bank.build_teacher build            # demo/teacher_review.html + data/bank/teacher_key.json (key refuses to be overwritten)
python -m bank.build_teacher score FILE.json  # per-system results from the teacher's exported answers

The page carries only opaque labels (Q01, Q01-A ...) and images. The map label -> real id and system lists lives ONLY in
data/bank/teacher_key.json.
"""
import base64
import json
import re
import sys

import numpy as np
import polars as pl

from bank.answer import build_index, display
from bank.fetch import BANK
from bank.eval import SEMESTERS, choose_queries, hkey
from pilot import config as C

PREFIX = "teacher-review"
N_QUERIES = 10
TOP = 5
MIN_CHARS = 20
SHUF = "teacher-review-shuf"
PAGE = C.ROOT / "demo" / "teacher_review.html"
KEY = BANK / "teacher_key.json"
MAX_BYTES = 12 * 1024 * 1024
SYSTEMS = ("Z_txt", "R20D1")  # R20D1 = the list production shows: rerank_final.parquet, D1 only (deviation 98)
VERSION = 2  # v1 compared Z_txt with the rerank before filtering (data/bank/teacher_v1); labels differ, so v1 answers must not be scored here
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
FORBIDDEN = ("z_txt", "r20", "rerank", "new_rank", "z_rank", "idea", "haiku", "claude", "anthropic", "nbrs", "system")


def excluded_ids() -> set[str]:
    """Every uuid mentioned in data/bank/eval, eval2, eval3 and eval4 query lists (those present)."""
    out: set[str] = set()
    for d in ("eval", "eval2", "eval3", "eval4"):
        p = BANK / d / "queries.json"
        if p.exists():
            out |= set(UUID.findall(p.read_text(encoding="utf-8")))
    return out


def label_candidates(qid: str, z: list[str], r: list[str]) -> list[dict]:
    """Union of both lists in an order shuffled by a seeded hash; labels A, B, ... follow the shuffled order."""
    ids = sorted(set(z) | set(r), key=lambda c: hkey(SHUF + "|" + qid, c))
    return [{"label": chr(65 + k), "cid": c, "Z_txt": z.index(c) + 1 if c in z else None, "R20D1": r.index(c) + 1 if c in r else None}
            for k, c in enumerate(ids)]


def select() -> list[dict]:
    sem = dict(pl.read_parquet(BANK / "items.parquet").select("id", "majorUnit").iter_rows())
    ocr = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
    rr = pl.read_parquet(BANK / "rerank_final.parquet")

    def crop(i: str) -> bool:
        return (BANK / "crops" / f"{i}.webp").exists()

    usable = {i for i, t in ocr.items() if len(t or "") >= MIN_CHARS and crop(i)}
    nb = (pl.read_parquet(BANK / "nbrs_Z_txt.parquet").filter(pl.col("qid").is_in(list(usable)) & pl.col("cid").is_in(list(usable)))
          .sort("qid", "rank"))
    zl: dict[str, list[str]] = {}
    for q, c in nb.select("qid", "cid").iter_rows():
        if len(zl.setdefault(q, [])) < TOP:
            zl[q].append(c)
    rl = {q: [c["cid"] for c in display(rows, d1_only=True)["similar"][:TOP]] for q, rows in build_index(rr).items()}
    ex = excluded_ids()
    ok = {q for q in set(rr["qid"].to_list()) & usable & set(zl)
          if q not in ex and all(crop(c) for c in rl.get(q, [])) and sem.get(q) in SEMESTERS}
    qs = choose_queries({q: sem[q] for q in ok}, ok, N_QUERIES, PREFIX)
    return [{"label": f"Q{k + 1:02d}", "qid": q, "semester": sem[q], "cands": label_candidates(q, zl[q], rl.get(q, []))}
            for k, q in enumerate(qs)]


def data_uri(i: str) -> str:
    return "data:image/webp;base64," + base64.b64encode((BANK / "crops" / f"{i}.webp").read_bytes()).decode()


def make_page(sel: list[dict]) -> str:
    data = [{"q": s["label"], "img": data_uri(s["qid"]),
             "c": [{"id": f'{s["label"]}-{c["label"]}', "img": data_uri(c["cid"])} for c in s["cands"]]} for s in sel]
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return TEMPLATE.replace("__DATA__", blob)


def leaks(html: str) -> list[str]:
    low = re.sub(r"data:image/webp;base64,[A-Za-z0-9+/=]+", "", html).lower()
    return [w for w in FORBIDDEN if w in low]


def build() -> None:
    sel = select()
    if KEY.exists():
        sys.exit(f"{KEY} exists: the key is fixed once the page is out")
    html = make_page(sel)
    assert not leaks(html), f"page leaks {leaks(html)}"
    assert len(html.encode()) < MAX_BYTES, "page too big"
    PAGE.write_text(html, encoding="utf-8")
    key = {"version": VERSION,
           "rule": f"prefix {PREFIX}, {N_QUERIES} queries even over semesters; candidates = union of Z_txt top-{TOP} and the production list "
                   f"(rerank_final.parquet, D1 only, first {TOP} of the similar section), shuffled by sha256 '{SHUF}|qid|cid'",
           "queries": {s["label"]: {"qid": s["qid"], "semester": s["semester"],
                                    "cands": {f'{s["label"]}-{c["label"]}': {"cid": c["cid"], "Z_txt": c["Z_txt"], "R20D1": c["R20D1"]}
                                              for c in s["cands"]}} for s in sel}}
    KEY.write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding="utf-8")
    n = sum(len(s["cands"]) for s in sel)
    print(f"{PAGE} {len(html.encode()) / 1e6:.2f} MB, {len(sel)} queries, {n} candidates")


# ----------------------------------------------------------------------------- scoring
def is_good(a: dict) -> bool:
    """Deviation 96: a same-template problem is not a good result, whatever its grade."""
    return a["grade"] >= 2 and not a.get("template")


def paired_stats(rows: dict[str, dict[str, float]]) -> dict:
    d = np.array([v["R20D1"] - v["Z_txt"] for v in rows.values()])
    boots = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
    return {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "final_better": int((d > 0).sum()), "ties": int((d == 0).sum()), "z_better": int((d < 0).sum())}


def score_rows(answers: dict, key: dict) -> dict:
    """Per-system stats over graded candidates, plus the paired per-query comparison production list - Z_txt (queries where every
    candidate of both lists is graded): on the good share (main reading, deviation 96) and on the mean grade."""
    ans = answers.get("answers", answers)
    per_sys: dict[str, list[tuple[str, dict]]] = {s: [] for s in SYSTEMS}
    qmean: dict[str, dict[str, float]] = {}
    qgood: dict[str, dict[str, float]] = {}
    qcount: dict[str, dict[str, float]] = {}
    for ql, q in key["queries"].items():
        full: dict[str, list[int]] = {s: [] for s in SYSTEMS}
        goods: dict[str, list[bool]] = {s: [] for s in SYSTEMS}
        complete = {s: True for s in SYSTEMS}
        for cl, c in q["cands"].items():
            a = ans.get(cl)
            for s in SYSTEMS:
                if c[s] is None:
                    continue
                if a is not None and a.get("grade") is not None:
                    per_sys[s].append((ql, a))
                    full[s].append(a["grade"])
                    goods[s].append(is_good(a))
                else:
                    complete[s] = False
        if all(complete.values()):  # an empty list is complete and counts as 0 good results
            qcount[ql] = {s: float(sum(goods[s])) for s in SYSTEMS}
        if all(complete[s] and full[s] for s in SYSTEMS):
            qmean[ql] = {s: float(np.mean(full[s])) for s in SYSTEMS}
            qgood[ql] = {s: float(np.mean(goods[s])) for s in SYSTEMS}
    out: dict = {"n_queries_total": len(key["queries"]), "n_queries_paired": len(qmean), "systems": {}}
    for s, rows in per_sys.items():
        n = len(rows)
        out["systems"][s] = {
            "n_graded": n, "n_queries": len({q for q, _ in rows}),
            "mean_grade": float(np.mean([a["grade"] for _, a in rows])) if n else None,
            "good_share": float(np.mean([is_good(a) for _, a in rows])) if n else None,
            "give_share": float(np.mean([bool(a.get("give")) for _, a in rows])) if n else None,
            "template_rate": float(np.mean([bool(a.get("template")) for _, a in rows])) if n else None}
    if qcount:
        out["n_queries_counted"] = len(qcount)
        out["paired_count"] = paired_stats(qcount)  # main reading: a share would reward a short list (2 of 2 beats 3 of 5)
    if qmean:
        out["paired_good"] = paired_stats(qgood)
        out["paired_grade"] = paired_stats(qmean)
    return out


def score(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        answers = json.load(fh)
    if answers.get("version") != VERSION:
        sys.exit(f"answers are version {answers.get('version')}, key is version {VERSION}: labels differ, refusing to score")
    res = score_rows(answers, json.loads(KEY.read_text(encoding="utf-8")))
    print(f"covers {res['n_queries_paired']} of {res['n_queries_total']} queries fully graded for the paired comparison "
          "(tiny sample: indicative only)")

    def f(x):
        return "n/a" if x is None else f"{x:.3f}"

    for s, d in res["systems"].items():
        print(f"{s}: graded {d['n_graded']} on {d['n_queries']} queries, good share {f(d['good_share'])}, mean grade {f(d['mean_grade'])}, "
              f"give-to-student {f(d['give_share'])}, template {f(d['template_rate'])}")
    for name in ("paired_count", "paired_good", "paired_grade"):  # good results per query, then good share, then mean grade
        p = res.get(name)
        if p:
            print(f"{name}: production list - Z_txt, per-query diff {p['mean_diff']:+.3f} (95% bootstrap CI {p['ci95'][0]:+.3f}..{p['ci95'][1]:+.3f}); "
                  f"production better {p['final_better']}, tie {p['ties']}, Z_txt better {p['z_better']}")
    if "paired_count" not in res:
        print("paired: no fully graded query")
    return res


TEMPLATE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>수학 문제 유사도 평가</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1c2330;--mut:#5b6678;--line:#d5dae3;--acc:#2563eb;--ok:#16a34a}
@media (prefers-color-scheme:dark){:root{--bg:#12161d;--card:#1b212b;--fg:#e8ecf3;--mut:#9aa6b8;--line:#334055;--acc:#6aa0ff;--ok:#4ade80}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 "Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR",sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px}
header h1{font-size:18px;margin:0}
.sub{font-size:12px;color:var(--mut);font-weight:400}
.bar{height:8px;background:var(--line);border-radius:4px;margin:8px 0 2px;overflow:hidden}
.bar i{display:block;height:100%;width:0;background:var(--acc);transition:width .2s}
#ptxt{font-size:13px;color:var(--mut)}
main{max-width:860px;margin:0 auto;padding:12px 16px 80px}
.intro{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;font-size:14px}
.intro ul{margin:6px 0 0;padding-left:18px}
section.q{margin-top:22px}
section.q>h2{font-size:17px;margin:0 0 6px}
img{display:block;max-width:100%;height:auto;background:#fff;border:1px solid var(--line);border-radius:6px}
.qbox{background:var(--card);border:2px solid var(--acc);border-radius:10px;padding:10px}
.ask{font-size:14px;color:var(--mut);margin:10px 2px 6px}
.cand{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;margin-top:10px}
.cand.done{border-color:var(--ok)}
.cand h3{font-size:14px;margin:0 0 6px;color:var(--mut)}
.grades{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:8px}
.grades label{position:relative;border:1px solid var(--line);border-radius:8px;font-size:13px;cursor:pointer;display:block;overflow:hidden}
.grades input{position:absolute;opacity:0;pointer-events:none}
.grades span{display:block;padding:8px;min-height:52px}
.grades b{font-size:16px;margin-right:4px}
.grades input:checked+span{background:var(--acc);color:#fff}
.grades input:focus-visible+span{outline:3px solid var(--ok)}
.checks{display:flex;flex-wrap:wrap;gap:6px 18px;margin-top:8px;font-size:14px}
.checks label{display:flex;gap:6px;align-items:center;cursor:pointer;min-height:32px}
.checks input{width:20px;height:20px}
.actions{margin-top:26px;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
button{font:inherit;background:var(--acc);color:#fff;border:0;border-radius:8px;padding:10px 18px;cursor:pointer}
@media (min-width:640px){.grades{grid-template-columns:repeat(4,1fr)}}
</style>
</head>
<body>
<header>
<h1>수학 문제 유사도 평가 <span class="sub">Blind similarity review</span></h1>
<div class="bar"><i id="pbar"></i></div>
<div id="ptxt">0 / 0</div>
</header>
<main>
<div class="intro">
<b>안내</b> <span class="sub">(Instructions)</span> 각 문제(파란 테두리) 아래의 후보 문제들을 읽고 점수를 매겨 주세요. 후보의 순서나 출처는 알 수 없습니다. 답은 자동 저장됩니다.
<ul>
<li><b>3</b> 같은 출제 의도, 같은 핵심 풀이 기법</li>
<li><b>2</b> 같은 출제 의도, 다른 기법이거나 매우 관련됨</li>
<li><b>1</b> 같은 단원일 뿐</li>
<li><b>0</b> 다르거나 쓸 수 없음</li>
</ul>
</div>
<div id="root"></div>
<div class="actions"><button id="export" type="button">답안 내보내기 (JSON)</button><span id="msg" class="sub" role="status"></span></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
var DATA = JSON.parse(document.getElementById("data").textContent);
var KEY = "teacher_review_v2_answers";
var LABELS = [[3, "같은 의도, 같은 핵심 기법"], [2, "같은 의도, 다른 기법 / 관련"], [1, "같은 단원만"], [0, "다르거나 쓸 수 없음"]];
var state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { state = {}; }
function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} }
function el(tag, cls, text) { var n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; }
function img(src, alt) { var i = el("img"); i.src = src; i.alt = alt; return i; }
function total() { return DATA.reduce(function (s, q) { return s + q.c.length; }, 0); }
function graded(id) { return state[id] && state[id].g !== undefined && state[id].g !== null; }
function done() { return Object.keys(state).filter(graded).length; }
function progress() {
  var d = done(), t = total();
  document.getElementById("pbar").style.width = (t ? 100 * d / t : 0) + "%";
  document.getElementById("ptxt").textContent = d + " / " + t + " 후보 평가 완료";
}
function rec(id) { return state[id] || (state[id] = {}); }
DATA.forEach(function (q, qi) {
  var sec = el("section", "q");
  sec.appendChild(el("h2", null, "문제 " + (qi + 1) + " / " + DATA.length));
  var box = el("div", "qbox"); box.appendChild(img(q.img, "문제 " + (qi + 1))); sec.appendChild(box);
  sec.appendChild(el("p", "ask", "아래 후보 중 실제로 학생에게 줄 만한 문제를 모두 고르세요. (Which would you actually give a student?)"));
  q.c.forEach(function (c, ci) {
    var card = el("div", "cand"); card.id = c.id;
    var name = "후보 " + String.fromCharCode(65 + ci);
    card.appendChild(el("h3", null, name));
    card.appendChild(img(c.img, name));
    var g = el("div", "grades");
    LABELS.forEach(function (l) {
      var lab = el("label"), inp = el("input"), sp = el("span");
      inp.type = "radio"; inp.name = "g-" + c.id; inp.value = l[0]; inp.setAttribute("aria-label", l[0] + " " + l[1]);
      if (state[c.id] && state[c.id].g === l[0]) inp.checked = true;
      inp.addEventListener("change", function () { rec(c.id).g = l[0]; card.classList.add("done"); save(); progress(); });
      sp.appendChild(el("b", null, String(l[0]))); sp.appendChild(document.createTextNode(l[1]));
      lab.appendChild(inp); lab.appendChild(sp); g.appendChild(lab);
    });
    card.appendChild(g);
    var ch = el("div", "checks");
    [["t", "같은 유형에 숫자만 바꾼 문제"], ["u", "학생에게 줄 만함"]].forEach(function (o) {
      var lab = el("label"), inp = el("input"); inp.type = "checkbox";
      inp.checked = !!(state[c.id] && state[c.id][o[0]]);
      inp.addEventListener("change", function () { rec(c.id)[o[0]] = inp.checked; save(); });
      lab.appendChild(inp); lab.appendChild(document.createTextNode(o[1])); ch.appendChild(lab);
    });
    card.appendChild(ch);
    if (graded(c.id)) card.classList.add("done");
    sec.appendChild(card);
  });
  document.getElementById("root").appendChild(sec);
});
progress();
document.getElementById("export").addEventListener("click", function () {
  var answers = {};
  DATA.forEach(function (q) { q.c.forEach(function (c) {
    var s = state[c.id] || {};
    answers[c.id] = { grade: graded(c.id) ? s.g : null, template: !!s.t, give: !!s.u };
  }); });
  var blob = new Blob([JSON.stringify({ version: 2, exported: new Date().toISOString(), answers: answers }, null, 1)], { type: "application/json" });
  var a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "teacher_review_answers.json";
  document.body.appendChild(a); a.click(); a.remove();
  document.getElementById("msg").textContent = done() + " / " + total() + " 평가 완료 상태로 저장했습니다.";
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        build()
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        sys.exit(__doc__)
