"""Expert boundary review: 15 real pairs, four questions per pair, about 20 minutes.

python -m bank.build_expert build            # demo/expert_boundary_review.html + data/bank/expert_key.json (key refuses to be overwritten)
python -m bank.build_expert score FILE.json  # compares the expert's answers with the LLM judges; results/pilot/expert_review.json

Pairs come from the judged eval9 pool, in hidden groups chosen so that the open boundaries appear: a changed story, a shared story with another idea, and
disputed templates. Pairs with broken context are screened out by reading the text, before grades are looked at (EXCLUDE). The page carries only labels (E01 ...) and images. Groups, ids, grades and flags live
ONLY in the key. This calibrates the boundary rule: it is not a blind comparison of systems, and the eval9 queries were already used.
"""
import base64
import hashlib
import json
import re
import sys

import numpy as np
import polars as pl

from bank import eval as ev
from bank.fetch import BANK
from bank.precision_fix import judged_lookup
from pilot import config as C

EVAL9 = BANK / "eval9"
DNA = BANK / "dna"
PAGE = C.ROOT / "demo" / "expert_boundary_review.html"
KEY = BANK / "expert_key.json"
RES = C.ROOT / "results" / "pilot" / "expert_review.json"
SIZES = {"story_change": 4, "template_disputed": 3, "template_both": 2, "same_story_other_idea": 2, "good_outside": 2, "wrong": 2}
GROUPS = tuple(SIZES)
KINDS = ("A", "B", "C", "D", "E", "F", "U")
NO_STEM = "sub-question without its stem"
EXCLUDE: dict[str, str] = {  # problem id -> why its text cannot be judged on its own; screened on text, before grades were read
    "12bb055b-848a-ba3c-0f78-077c38aac321": NO_STEM, "78d0108a-3413-306a-4a4d-18546e20f2ee": NO_STEM, "e54b3e1c-53f2-b788-95a6-e7c24fd33346": NO_STEM,
    "a6444a9f-434b-71ff-b737-f2b040430cb1": NO_STEM, "b9d02e37-f209-9b74-daad-df73fe307d1d": NO_STEM, "d8c72f32-e379-638d-5bd1-67e21464ace1": NO_STEM}
FORBIDDEN = tuple(GROUPS) + ("z_txt", "rerank", "haiku", "claude", "anthropic", "judge", "uuid")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def h(*x: str) -> str:
    return hashlib.sha256("|".join(("expert-review",) + x).encode()).hexdigest()


def group_of(j: dict, top20: bool, low_surface: bool, high_surface: bool, high_move: bool) -> str | None:
    """Hidden group of one judged pair; None when it fits no group. low_surface and high_surface are the lower and upper quartile of
    cos(surface) over the pool, high_move is cos(move) at or above its median."""
    if j["final"] < 2:
        return "same_story_other_idea" if high_surface else "wrong"
    if j["y_and"]:
        return "template_both"
    if low_surface and high_move:
        return "story_change"
    if j["y_or"]:
        return "template_disputed"
    return "good_outside" if not top20 else None


def order_key(p: dict, group: str) -> tuple:
    """The most different surfaces first for a changed story, the most alike first for a shared story; hash order otherwise."""
    tie = h(p["qid"], p["cid"])
    if group == "story_change":
        return (p.get("cos_surface", 0.0), tie)
    if group == "same_story_other_idea":
        return (-p.get("cos_surface", 0.0), tie)
    return (0.0, tie)


def pick(pairs: list[dict], sizes: dict[str, int] = SIZES, exclude: dict[str, str] | None = None) -> list[dict]:
    """sizes[g] pairs per group in hash order, each problem used once across all groups, screened problems left out."""
    exclude = EXCLUDE if exclude is None else exclude
    used: set[str] = set()
    out: list[dict] = []
    for g, size in sizes.items():
        n = 0
        for p in sorted((x for x in pairs if x["group"] == g), key=lambda x: order_key(x, g)):
            if n == size:
                break
            if p["qid"] in used or p["cid"] in used or p["qid"] in exclude or p["cid"] in exclude:
                continue
            used |= {p["qid"], p["cid"]}
            out.append(p)
            n += 1
    return sorted(out, key=lambda x: h("order", x["qid"], x["cid"]))


def field_cosines(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], dict[str, float]]:
    """cos(surface) and cos(move) of the DNA fields; pairs without a DNA record are left out."""
    names = (DNA / "dna_ids.txt").read_text(encoding="utf-8").split("\n")
    pos = {k: n for n, k in enumerate(names)}
    E = np.load(DNA / "dna_Z_txt.npy", mmap_mode="r")
    out = {}
    for q, c in pairs:
        if all(f"{i}|{f}" in pos for i in (q, c) for f in ("surface", "move")):
            out[(q, c)] = {f: float(np.dot(E[pos[f"{q}|{f}"]], E[pos[f"{c}|{f}"]])) for f in ("surface", "move")}
    return out


def candidates() -> list[dict]:
    lists = json.loads((EVAL9 / "rankings_all.json").read_text(encoding="utf-8"))
    J = judged_lookup(ev.pairs_of(lists), [EVAL9 / "judg" / "pool"])
    top20 = {(q, c) for q, c, r in pl.read_parquet(BANK / "nbrs_Z_txt.parquet").select("qid", "cid", "rank").iter_rows() if r <= 20}
    sem = dict(pl.read_parquet(BANK / "items.parquet").select("id", "majorUnit").iter_rows())
    fields = field_cosines(list(J))
    surf, move = np.array([v["surface"] for v in fields.values()]), np.array([v["move"] for v in fields.values()])
    lo, hi, mid = np.percentile(surf, 25), np.percentile(surf, 75), np.median(move)
    out = []
    for (q, c), j in J.items():
        if (q, c) not in fields:
            continue
        f = fields[(q, c)]
        g = group_of(j, (q, c) in top20, f["surface"] <= lo, f["surface"] >= hi, f["move"] >= mid)
        if g and (BANK / "crops" / f"{q}.webp").exists() and (BANK / "crops" / f"{c}.webp").exists():
            out.append({"qid": q, "cid": c, "group": g, "final": j["final"], "y_or": j["y_or"], "y_and": j["y_and"], "top20": (q, c) in top20, "semester": sem.get(q),
                        "cos_surface": f["surface"], "cos_move": f["move"]})
    return out


def data_uri(i: str) -> str:
    return "data:image/webp;base64," + base64.b64encode((BANK / "crops" / f"{i}.webp").read_bytes()).decode()


def leaks(html: str) -> list[str]:
    low = re.sub(r"data:image/webp;base64,[A-Za-z0-9+/=]+", "", html).lower()
    found = [w for w in FORBIDDEN if w in low]
    return found + (["uuid-value"] if UUID.search(low) else [])


def build() -> None:
    if KEY.exists():
        sys.exit(f"{KEY} exists: the key is fixed once the page is out")
    sel = pick(candidates())
    counts = {g: sum(p["group"] == g for p in sel) for g in GROUPS}
    assert counts == SIZES, counts
    labelled = [{"label": f"E{k + 1:02d}"} | p for k, p in enumerate(sel)]
    blob = json.dumps([{"id": p["label"], "a": data_uri(p["qid"]), "b": data_uri(p["cid"])} for p in labelled], ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", blob)
    assert not leaks(html), leaks(html)
    PAGE.write_text(html, encoding="utf-8")
    KEY.write_text(json.dumps({"version": 1, "rule": "eval9 judged pool, group sizes in SIZES, sha256 order, each problem once, EXCLUDE screened on text", "excluded": EXCLUDE, "pairs": labelled}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{PAGE} {len(html.encode()) / 1e6:.2f} MB, {len(labelled)} pairs", counts)


def score_rows(answers: dict, key: dict) -> dict:
    """Expert kind by hidden group, and agreement of the template decision with the LLM flags under both readings of the boundary."""
    ans = answers.get("answers", answers)
    by: dict[str, dict[str, int]] = {g: {k: 0 for k in KINDS} | {"unanswered": 0} for g in GROUPS}
    next_yes: dict[str, list[bool]] = {g: [] for g in GROUPS}
    strict, broad = [], []
    for p in key["pairs"]:
        a = ans.get(p["label"]) or {}
        kind = a.get("kind")
        by[p["group"]][kind if kind in KINDS else "unanswered"] += 1
        if a.get("next") in ("yes", "no"):
            next_yes[p["group"]].append(a["next"] == "yes")
        if kind in ("A", "B", "C", "D", "E", "F"):
            strict.append((kind == "A") == bool(p["y_or"]))
            broad.append((kind in ("A", "B")) == bool(p["y_or"]))
    rate = lambda v: sum(v) / len(v) if v else None
    return {"answered": len(strict), "total": len(key["pairs"]), "kind_by_group": by, "give_next_share_by_group": {g: rate(v) for g, v in next_yes.items()},
            "agree_with_llm_flag_if_template_is_A": rate(strict), "agree_with_llm_flag_if_template_is_A_or_B": rate(broad),
            "note": "15 pairs calibrate a rule. These are not estimates of system quality."}


def score(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        answers = json.load(fh)
    res = score_rows(answers, json.loads(KEY.read_text(encoding="utf-8")))
    RES.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return res


TEMPLATE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>문제 유사도 경계 검토</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1c2330;--mut:#5b6678;--line:#d5dae3;--acc:#2563eb;--ok:#16a34a}
@media (prefers-color-scheme:dark){:root{--bg:#12161d;--card:#1b212b;--fg:#e8ecf3;--mut:#9aa6b8;--line:#334055;--acc:#6aa0ff;--ok:#4ade80}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 "Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR",sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px}
h1{font-size:18px;margin:0}
.en{font-size:13px;color:var(--mut);font-weight:400}
.bar{height:8px;background:var(--line);border-radius:4px;margin:8px 0 2px;overflow:hidden}
.bar i{display:block;height:100%;width:0;background:var(--acc)}
main{max-width:980px;margin:0 auto;padding:12px 16px 80px}
.box{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;font-size:14px}
section{margin-top:22px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
section.done{border-color:var(--ok)}
section h2{font-size:16px;margin:0 0 8px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px}
@media (max-width:720px){.pair{grid-template-columns:1fr}}
.pair h3{font-size:13px;color:var(--mut);margin:0 0 4px}
img{display:block;max-width:100%;height:auto;background:#fff;border:1px solid var(--line);border-radius:6px}
fieldset{border:0;padding:0;margin:12px 0 0}
legend,.q{font-size:14px;font-weight:700;padding:0;margin-bottom:4px;display:block}
.opts{display:grid;gap:4px}
.opts label{display:flex;gap:8px;align-items:flex-start;font-size:14px;border:1px solid var(--line);border-radius:8px;padding:6px 8px;cursor:pointer}
.row{display:flex;flex-wrap:wrap;gap:6px}
input[type=radio]{width:18px;height:18px;flex:none;margin-top:2px}
textarea{width:100%;min-height:52px;font:inherit;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:6px 8px}
.actions{margin-top:24px;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
button{font:inherit;background:var(--acc);color:#fff;border:0;border-radius:8px;padding:10px 18px;cursor:pointer}
</style>
</head>
<body>
<header>
<h1>문제 유사도 경계 검토 <span class="en">Problem similarity boundary review</span></h1>
<div class="bar"><i id="pbar"></i></div>
<div id="ptxt" class="en"></div>
</header>
<main>
<div class="box">
<b>안내</b> <span class="en">Instructions</span><br>
문제 A를 푼 학생에게 문제 B를 다음 문제로 준다고 생각하고 답해 주세요. 답은 자동 저장되며, 마지막에 파일로 내보낼 수 있습니다. 약 20분 걸립니다. 이 쌍들의 출처나 시스템 정보는 표시되지 않습니다.<br>
<span class="en">Imagine a student has just solved A and receives B next. Answers save automatically and can be exported at the end. About 20 minutes. Sources and system information are not shown.</span>
</div>
<div id="root"></div>
<div class="actions"><button id="export" type="button">답안 내보내기 (JSON) / Export answers</button><span id="msg" class="en" role="status"></span></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
var DATA = JSON.parse(document.getElementById("data").textContent);
var KEY = "expert_boundary_v1_answers";
var KIND = [["A", "숫자·이름만 바뀐 문제", "Only numbers or names changed"],
            ["B", "소재는 다르지만 같은 절차를 바로 적용", "New story, the same steps apply directly"],
            ["C", "전이: 같은 핵심 아이디어, 새로운 대응이나 표현을 스스로 찾아야 함", "Transfer: same key idea, the student must find a new mapping or representation"],
            ["D", "같은 출제 의도, 다른 풀이 기법", "Same intention, a different technique"],
            ["E", "같은 단원일 뿐, 의도와 기법이 다름", "Same unit only, intention and technique differ"],
            ["F", "소재만 같거나 관련 없음", "Only the story matches, or unrelated"],
            ["U", "판단하기 어려움 (자료 부족 포함)", "Cannot decide, including missing context"]];
var NEXT = [["yes", "예 / Yes"], ["no", "아니요 / No"], ["depends", "학생 수준에 따라 / Depends on the student"]];
var state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { state = {}; }
function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} }
function el(t, c, x) { var n = document.createElement(t); if (c) n.className = c; if (x != null) n.textContent = x; return n; }
function rec(id) { return state[id] || (state[id] = {}); }
function done(id) { return !!(state[id] && state[id].kind); }
function progress() {
  var d = DATA.filter(function (p) { return done(p.id); }).length;
  document.getElementById("pbar").style.width = (100 * d / DATA.length) + "%";
  document.getElementById("ptxt").textContent = d + " / " + DATA.length;
  DATA.forEach(function (p) { document.getElementById(p.id).classList.toggle("done", done(p.id)); });
}
function radios(id, field, opts, cls, label) {
  var f = el("fieldset"), box = el("div", cls);
  f.appendChild(el("legend", null, label));
  opts.forEach(function (o) {
    var l = el("label"), i = el("input");
    i.type = "radio"; i.name = field + "-" + id; i.value = o[0];
    if (state[id] && state[id][field] === o[0]) i.checked = true;
    i.addEventListener("change", function () { rec(id)[field] = o[0]; save(); progress(); });
    l.appendChild(i); l.appendChild(document.createTextNode(o[2] ? o[0] + ". " + o[1] + " / " + o[2] : o[1]));
    box.appendChild(l);
  });
  f.appendChild(box); return f;
}
function text(id, field, label) {
  var w = el("div"), t = el("textarea"), lab = el("label", "q", label);
  fieldSpacing(w);
  t.id = field + "-" + id; lab.htmlFor = t.id; t.value = (state[id] && state[id][field]) || "";
  t.addEventListener("input", function () { rec(id)[field] = t.value; save(); });
  w.appendChild(lab); w.appendChild(t); return w;
}
function fieldSpacing(n) { n.style.marginTop = "12px"; }
DATA.forEach(function (p, k) {
  var s = el("section"); s.id = p.id;
  s.appendChild(el("h2", null, "쌍 " + (k + 1) + " / " + DATA.length));
  var pair = el("div", "pair");
  [["문제 A / Problem A", p.a], ["문제 B / Problem B", p.b]].forEach(function (x) {
    var c = el("div"), i = el("img"); c.appendChild(el("h3", null, x[0])); i.src = x[1]; i.alt = x[0]; c.appendChild(i); pair.appendChild(c);
  });
  s.appendChild(pair);
  s.appendChild(text(p.id, "move", "1. 두 풀이를 잇는 구체적인 핵심 아이디어가 있다면 무엇입니까? 단원 이름이 아니라 짧은 문장으로, 없으면 '없음'. / Which concrete key idea links the two solutions, if any? A short phrase, not a unit name, or 'none'."));
  s.appendChild(text(p.id, "decide", "2. A를 풀고 난 학생이 B에서 새로 판단해야 하는 것은 무엇입니까? / After solving A, what must the student newly decide in B?"));
  s.appendChild(radios(p.id, "kind", KIND, "opts", "3. 이 쌍은 어디에 가장 가깝습니까? / Which is this pair closest to?"));
  s.appendChild(radios(p.id, "next", NEXT, "row opts", "4. A를 푼 학생에게 B를 다음 문제로 주겠습니까? / Would you give B next after A?"));
  s.appendChild(text(p.id, "note", "메모 (선택) / Note (optional)"));
  document.getElementById("root").appendChild(s);
});
progress();
document.getElementById("export").addEventListener("click", function () {
  var answers = {};
  DATA.forEach(function (p) { var a = state[p.id] || {}; answers[p.id] = { move: a.move || "", decide: a.decide || "", kind: a.kind || null, next: a.next || null, note: a.note || "" }; });
  var blob = new Blob([JSON.stringify({ version: 1, exported: new Date().toISOString(), answers: answers }, null, 1)], { type: "application/json" });
  var a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "expert_boundary_answers.json";
  document.body.appendChild(a); a.click(); a.remove();
  document.getElementById("msg").textContent = DATA.filter(function (p) { return done(p.id); }).length + " / " + DATA.length;
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        sys.exit(__doc__)
