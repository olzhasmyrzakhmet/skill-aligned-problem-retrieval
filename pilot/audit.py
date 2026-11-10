"""User link audit as one self-contained HTML (crop + solution block side by side, y/n), and its ingest.

    python -m pilot.audit build            # -> results/pilot/link_audit.html  (contains company crops: keep local)
    python -m pilot.audit ingest FILE      # FILE = link_audit_judgments.json downloaded from the page -> data/gold/judgments.jsonl
"""
import base64
import html
import json
import sys
import time

import polars as pl

from pilot import config as C

OUT = C.RES_DIR / "link_audit.html"
JUDG = C.ROOT / "data" / "gold" / "judgments.jsonl"

PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>link audit</title><style>
:root{--bg:#fafafa;--fg:#111;--card:#fff;--bd:#ddd;--ok:#d9f2dd;--no:#fbdada}
@media(prefers-color-scheme:dark){:root{--bg:#111;--fg:#eee;--card:#1b1b1b;--bd:#333;--ok:#1d3a22;--no:#4a2323}}
body{font-family:system-ui,sans-serif;margin:0;background:var(--bg);color:var(--fg)}
header{position:sticky;top:0;background:#222;color:#fff;padding:8px 16px;display:flex;gap:16px;align-items:center;z-index:5}
.t{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 16px;padding:10px;background:var(--card);border:1px solid var(--bd)}
.t.y{background:var(--ok)}.t.n{background:var(--no)}.t.cur{outline:3px solid #36f}
img{max-width:100%}pre{white-space:pre-wrap;font-size:14px;margin:0;max-height:320px;overflow:auto}
.h{grid-column:1/3;display:flex;gap:12px;align-items:center;font-size:14px}.ans{background:#ffe9a8;color:#000;padding:2px 8px}
button{font-size:15px;padding:4px 14px}@media(max-width:700px){.t{grid-template-columns:1fr}.h{grid-column:1}}
</style></head><body>
<header><b>Link audit</b><span id="prog"></span><span>Is the right-hand solution the solution of the left-hand problem? y = yes, n = no, u = undo, arrows = move.</span>
<button onclick="exp()">Export</button></header><main id="m">__ITEMS__</main>
<script>
const ids=__IDS__;let st={};try{st=JSON.parse(localStorage.getItem('linkaudit')||'{}')}catch(e){}
let cur=0;
function paint(){let n=0;ids.forEach((id,i)=>{const e=document.getElementById('t'+i);e.className='t'+(st[id]?' '+st[id]:'')+(i==cur?' cur':'');if(st[id])n++});
 document.getElementById('prog').textContent=n+' / '+ids.length;}
function set(v){const id=ids[cur];if(v){st[id]=v;if(cur<ids.length-1)cur++}else{delete st[id]}
 try{localStorage.setItem('linkaudit',JSON.stringify(st))}catch(e){}paint();document.getElementById('t'+cur).scrollIntoView({block:'center'})}
document.addEventListener('keydown',e=>{if(e.key=='y'||e.key=='n')set(e.key);else if(e.key=='u'){if(cur>0&&!st[ids[cur]])cur--;set(null)}
 else if(e.key=='ArrowDown'&&cur<ids.length-1){cur++;paint();document.getElementById('t'+cur).scrollIntoView({block:'center'})}
 else if(e.key=='ArrowUp'&&cur>0){cur--;paint();document.getElementById('t'+cur).scrollIntoView({block:'center'})}});
ids.forEach((id,i)=>document.getElementById('t'+i).addEventListener('click',()=>{cur=i;paint()}));
function exp(){const b=new Blob([JSON.stringify(st,null,1)],{type:'application/json'});const a=document.createElement('a');
 a.href=URL.createObjectURL(b);a.download='link_audit_judgments.json';a.click()}
paint();
</script></body></html>"""


def build() -> None:
    tasks = pl.read_parquet(C.PILOT_DIR / "tasks_link.parquet").sort("order")
    items = pl.read_parquet(C.ITEMS_OUT).select("id", "number", "answer", "workbookId")
    blocks = pl.read_parquet(C.PILOT_DIR / "blocks.parquet").select("id", "block_text", "offset", "side", "verify")
    df = tasks.join(items, left_on="qid", right_on="id").join(blocks, left_on="qid", right_on="id").sort("order")
    parts = []
    for i, r in enumerate(df.iter_rows(named=True)):
        b64 = base64.b64encode((C.CROP_DIR / f"{r['qid']}.webp").read_bytes()).decode()
        parts.append(
            f'<section class="t" id="t{i}"><div class="h"><b>#{i + 1}</b><span>번호 {html.escape(r["number"] or "")}</span>'
            f'<span class="ans">DB 정답: {html.escape(r["answer"] or "")}</span>'
            f'<span>wb {r["workbookId"][:8]} · block offset {r["offset"]:+d} side {r["side"]} · {r["verify"]}</span></div>'
            f'<div><img src="data:image/webp;base64,{b64}"></div><div><pre>{html.escape(r["block_text"] or "")}</pre></div></section>')
    C.RES_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(PAGE.replace("__ITEMS__", "\n".join(parts)).replace("__IDS__", json.dumps(df["qid"].to_list())), encoding="utf-8")
    print(f"wrote {OUT} ({df.height} items)")


def ingest(path: str) -> None:
    st = json.loads(open(path, encoding="utf-8").read())
    JUDG.parent.mkdir(parents=True, exist_ok=True)
    with JUDG.open("a", encoding="utf-8") as f:
        for qid, g in st.items():
            f.write(json.dumps({"kind": "link", "qid": qid, "cid": None, "grade": g, "sec": None,
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "relabel": False, "session": "audit_html"}) + "\n")
    print(f"appended {len(st)} judgments to {JUDG}")


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else ingest(sys.argv[2])
