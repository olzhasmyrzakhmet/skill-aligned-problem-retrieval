"""Idea A product demo: demo/homework_finder.html, self-contained. Norm: SOLUTION_BRAIN.md 6.5.

python -m bank.idea_a_demo [--labels data/bank/idea_a/rerank_a.parquet] [--featured 60]

Display order is the frozen test rule's (bank.idea_a_eval.order_scale): "yes" only, close matches first, one problem per duplicate family, at most five.
Featured queries are hash-chosen across semesters and never come from an evaluation set. A problem with no question on its page is never shown.
"""
import argparse
import base64
import io
import json
from collections import defaultdict
from pathlib import Path

import polars as pl
from PIL import Image

from bank import idea_a as I
from bank import idea_a_bank as B
from bank.fetch import BANK
from pilot import config as C

OUT = C.ROOT / "demo" / "homework_finder.html"
TEMPLATE = Path(__file__).parent / "idea_a_demo.html"
WIDTH = 620
MAX_BYTES = 15_000_000
NOTE = ("Bank: middle-school problems from the company's workbooks. Each list is built before use by a text search followed by a language-model check against the agreed definition of similarity. "
        "Labels are model judgements and were not validated by teachers; they can be wrong. Numbers in problem text come from OCR, so some can be misread.")


def picture(i: str) -> str:
    im = Image.open(I.crop_path(i)).convert("RGB")
    if im.width > WIDTH:
        im = im.resize((WIDTH, max(1, round(im.height * WIDTH / im.width))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=72, method=6)
    return base64.b64encode(buf.getvalue()).decode()


def order(rows: list[dict], fam: dict[str, str]) -> list[dict]:
    from bank.idea_a_eval import order_scale
    by = {r["cid"]: r for r in rows}
    return [by[c] for c in order_scale(rows, fam)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=B.RES)
    ap.add_argument("--featured", type=int, default=60)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--show", choices=("all", "exact"), default="all", help="what the page shows first")
    ap.add_argument("--none", type=int, default=3, help="featured queries with no suitable result")
    a = ap.parse_args()
    ctx = I.load_ctx()
    ta = {r["id"]: r for r in pl.read_parquet(I.TEXT_A).select("id", "stem", "status").iter_rows(named=True)}
    from bank.idea_a_eval import families
    fam = families()
    held = B.held_query_ids()
    by: dict[str, list[dict]] = defaultdict(list)
    for r in pl.read_parquet(a.labels).iter_rows(named=True):
        if ta[r["cid"]]["status"] != "missing":
            by[r["qid"]].append(r)
    good, none = defaultdict(list), defaultdict(list)
    for q, rows in by.items():
        if q in held or ta[q]["status"] == "missing" or not I.crop_path(q).exists():
            continue
        shown = order(rows, fam)
        if not all(I.crop_path(r["cid"]).exists() for r in shown):
            continue
        if len(shown) >= 3 and sum(r["verdict"] == "exact" for r in shown) >= 2:
            good[ctx["sem"][q]].append(q)
        elif not shown:
            none[ctx["sem"][q]].append(q)
    pick: list[str] = []
    for src, n in ((none, a.none), (good, a.featured - a.none)):
        for s in src:
            src[s].sort(key=lambda q: I.hkey("demo", q))
        got = 0
        while got < n and any(src.values()):
            for s in I.SEMESTERS:
                if src.get(s) and got < n:
                    pick.append(src[s].pop(0))
                    got += 1
    items = []
    for q in sorted(pick, key=lambda q: (ctx["sem"][q], I.hkey("order", q))):
        shown = order(by[q], fam)
        items.append({"sem": ctx["sem"][q], "unit": ctx["minor"][q], "img": picture(q), "stem": ta[q]["stem"], "skill": by[q][0]["skill"],
                      "r": [{"v": r["verdict"], "rel": r["relation"], "d": r["difficulty"], "why": r["reason"], "sem": ctx["sem"][r["cid"]], "img": picture(r["cid"]), "stem": ta[r["cid"]]["stem"]} for r in shown]})
    html = TEMPLATE.read_text(encoding="utf-8").replace("__NOTE__", NOTE).replace("__DATA__", json.dumps({"sems": I.SEMESTERS, "q": items, "show": a.show}, ensure_ascii=False))
    if len(html.encode()) > MAX_BYTES:
        raise SystemExit(f"page too large: {len(html.encode())} bytes")
    a.out.write_text(html, encoding="utf-8")
    print(a.out, round(len(html.encode()) / 1e6, 2), "MB", len(items), "queries", "labels", a.labels)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    main()
