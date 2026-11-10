"""P4 user method-label audit: 60 tasks as one self-contained HTML (crop + solution block + proposed method, y/n).

    python -m pilot.audit_method build [--n 60]    # -> results/pilot/method_audit.html + data/pilot/tasks_method.parquet
    python -m pilot.audit_method ingest FILE       # method_audit_judgments.json -> data/gold/judgments.jsonl (kind=method)
Tasks: agree=True labels with method != '기타', train + held-out, seed 0, gold-candidate ids and answer-only blocks excluded.
Contains company crops: keep local.
"""
import argparse
import base64
import html
import json
import random
import time

import polars as pl

from pilot import config as C

OUT = C.RES_DIR / "method_audit.html"
JUDG = C.ROOT / "data" / "gold" / "judgments.jsonl"
OTHER = "기타"

PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>method audit</title><style>
:root{--bg:#fafafa;--fg:#111;--card:#fff;--bd:#ddd;--ok:#d9f2dd;--no:#fbdada}
@media(prefers-color-scheme:dark){:root{--bg:#111;--fg:#eee;--card:#1b1b1b;--bd:#333;--ok:#1d3a22;--no:#4a2323}}
body{font-family:system-ui,sans-serif;margin:0;background:var(--bg);color:var(--fg)}
header{position:sticky;top:0;background:#222;color:#fff;padding:8px 16px;display:flex;gap:16px;align-items:center;z-index:5;flex-wrap:wrap}
.t{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 16px;padding:10px;background:var(--card);border:1px solid var(--bd)}
.t.y{background:var(--ok)}.t.n{background:var(--no)}.t.cur{outline:3px solid #36f}
img{max-width:100%}pre{white-space:pre-wrap;font-size:14px;margin:0;max-height:320px;overflow:auto}
.h{grid-column:1/3;display:flex;gap:12px;align-items:center;font-size:15px;flex-wrap:wrap}.m{background:#ffe9a8;color:#000;padding:3px 10px;font-weight:700;font-size:17px}
button{font-size:15px;padding:4px 14px}select{font-size:14px;max-width:260px}@media(max-width:700px){.t{grid-template-columns:1fr}.h{grid-column:1}}
</style></head><body>
<header><b>Method audit</b><span id="prog"></span><span>Is the yellow method the MAIN solving principle of the solution (right) for the problem (left)? y = yes, n = no, u = undo, arrows = move. For n you may pick the right method in the list.</span>
<button onclick="exp()">Export</button></header><main id="m">__ITEMS__</main>
<script>
const ids=__IDS__;let st={},fx={};try{st=JSON.parse(localStorage.getItem('methaudit')||'{}');fx=JSON.parse(localStorage.getItem('methfix')||'{}')}catch(e){}
let cur=0;
function save(){try{localStorage.setItem('methaudit',JSON.stringify(st));localStorage.setItem('methfix',JSON.stringify(fx))}catch(e){}}
function paint(){let n=0;ids.forEach((id,i)=>{const e=document.getElementById('t'+i);e.className='t'+(st[id]?' '+st[id]:'')+(i==cur?' cur':'');if(st[id])n++});
 document.getElementById('prog').textContent=n+' / '+ids.length;}
function go(){document.getElementById('t'+cur).scrollIntoView({block:'center'})}
function set(v){const id=ids[cur];if(v){st[id]=v;if(cur<ids.length-1)cur++}else{delete st[id]}save();paint();go()}
document.addEventListener('keydown',e=>{if(e.target.tagName=='SELECT')return;if(e.key=='y'||e.key=='n')set(e.key);else if(e.key=='u'){if(cur>0&&!st[ids[cur]])cur--;set(null)}
 else if(e.key=='ArrowDown'&&cur<ids.length-1){cur++;paint();go()}
 else if(e.key=='ArrowUp'&&cur>0){cur--;paint();go()}});
ids.forEach((id,i)=>{document.getElementById('t'+i).addEventListener('click',()=>{cur=i;paint()});
 const s=document.getElementById('s'+i);if(fx[id])s.value=fx[id];s.addEventListener('change',()=>{fx[id]=s.value;save()})});
function exp(){const o={};ids.forEach(id=>{if(st[id])o[id]={grade:st[id],fix:fx[id]||null}});const b=new Blob([JSON.stringify(o,null,1)],{type:'application/json'});const a=document.createElement('a');
 a.href=URL.createObjectURL(b);a.download='method_audit_judgments.json';a.click()}
paint();
</script></body></html>"""


def make_tasks(n: int) -> pl.DataFrame:
    gold = set(json.loads(C.GOLD_CANDS.read_text(encoding="utf-8"))["in_unit"])
    lab = pl.read_parquet(C.PILOT_DIR / "labels.parquet")
    blk = pl.read_parquet(C.PILOT_DIR / "blocks.parquet").select("id", "answer_only", "status")
    pool = lab.join(blk, on="id").filter(
        pl.col("agree") & (pl.col("method") != OTHER) & ~pl.col("answer_only") & (pl.col("status") == "linked")
        & ~pl.col("id").is_in(list(gold)))
    ids = sorted(pool["id"].to_list())
    random.Random(0).shuffle(ids)
    sel = ids[:n]
    return pl.DataFrame({"qid": sel, "cid": [None] * len(sel), "kind": ["method"] * len(sel), "order": list(range(len(sel)))},
                        schema={"qid": pl.String, "cid": pl.String, "kind": pl.String, "order": pl.Int64})


def build(n: int) -> None:
    tasks = make_tasks(n)
    tasks.write_parquet(C.PILOT_DIR / "tasks_method.parquet")
    lab = pl.read_parquet(C.PILOT_DIR / "labels.parquet").select("id", "method", "free_label", "role", "link_rule")
    items = pl.read_parquet(C.ITEMS_OUT).select("id", "number", "answer", "workbookId")
    blk = pl.read_parquet(C.PILOT_DIR / "blocks.parquet").select("id", "block_text")
    df = tasks.join(items, left_on="qid", right_on="id").join(blk, left_on="qid", right_on="id").join(
        lab, left_on="qid", right_on="id").sort("order")
    names = [e["name"] for e in json.loads((C.PILOT_DIR / "method_catalogue.json").read_text(encoding="utf-8"))["entries"]]
    opts = '<option value="">(correct method if n)</option>' + "".join(
        f'<option>{html.escape(x)}</option>' for x in names + [OTHER])
    parts = []
    for i, r in enumerate(df.iter_rows(named=True)):
        b64 = base64.b64encode((C.CROP_DIR / f"{r['qid']}.webp").read_bytes()).decode()
        parts.append(
            f'<section class="t" id="t{i}"><div class="h"><b>#{i + 1}</b><span class="m">{html.escape(r["method"])}</span>'
            f'<span>free: {html.escape(r["free_label"] or "")}</span><span>번호 {html.escape(r["number"] or "")} · '
            f'DB 정답 {html.escape(r["answer"] or "")} · {r["role"]}</span><select id="s{i}">{opts}</select></div>'
            f'<div><img src="data:image/webp;base64,{b64}"></div><div><pre>{html.escape(r["block_text"] or "")}</pre></div></section>')
    C.RES_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(PAGE.replace("__ITEMS__", "\n".join(parts)).replace("__IDS__", json.dumps(df["qid"].to_list())), encoding="utf-8")
    print(f"wrote {OUT} ({df.height} items; train {int((df['role'] == 'train').sum())}, heldout {int((df['role'] == 'heldout').sum())})")


def ingest(path: str) -> None:
    st = json.loads(open(path, encoding="utf-8").read())
    JUDG.parent.mkdir(parents=True, exist_ok=True)
    with JUDG.open("a", encoding="utf-8") as f:
        for qid, v in st.items():
            f.write(json.dumps({"kind": "method", "qid": qid, "cid": None, "grade": v["grade"], "fix": v.get("fix"),
                                "sec": None, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "relabel": False,
                                "session": "method_audit_html"}, ensure_ascii=False) + "\n")
    print(f"appended {len(st)} method judgments to {JUDG}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "ingest"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    build(a.n) if a.cmd == "build" else ingest(a.arg)
