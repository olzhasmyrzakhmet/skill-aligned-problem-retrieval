"""One-off check of an external review's claims (2026-11-03). Read-only; prints numbers. Post hoc, not a gold result."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import requests

from pilot import config as C
from pilot.check_judgments import GOLD
from pilot.env_keys import env_vars
from pilot.eval_gold import final_grades, top_lists, view_gain
from pilot.metrics import graded_ndcg_at_k, paired_bootstrap
from pilot.pools import nbrs_path

BANK = C.ROOT / "data" / "bank"


def recall_and_oracle() -> None:
    cands = json.loads(C.GOLD_CANDS.read_text(encoding="utf-8"))["primary_36"]
    j = view_gain(final_grades(pl.read_parquet(GOLD / "gold_judgments.parquet")), "primary").filter(pl.col("qid").is_in(cands))
    gain = {(q, c): g for q, c, g in j.select("qid", "cid", "gain").iter_rows()}
    z = top_lists(pl.read_parquet(nbrs_path("Z_txt")), depth=50)
    good = {(q, c) for (q, c), g in gain.items() if g >= 2}
    for k in (5, 20, 24, 50):
        per = []
        hit = 0
        for q in cands:
            g = {c for a, c in good if a == q}
            if not g:
                continue
            found = g & set(z[q][:k])
            per.append(len(found) / len(g))
            hit += bool(found)
        tot = sum(1 for a, c in good if c in z[a][:k])
        print(f"good analogs in Z_txt top-{k}: pooled {tot}/{len(good)} = {tot / len(good):.3f}; mean per query {np.mean(per):.3f}; queries with any {hit}/{len(per)}")
    now, oracle = [], []
    for q in cands:
        ideal = [g for (a, _), g in gain.items() if a == q]
        now.append(graded_ndcg_at_k([gain.get((q, c), 0.0) for c in z[q][:5]], ideal))
        top = sorted((gain.get((q, c), 0.0) for c in z[q][:20]), reverse=True)[:5]
        oracle.append(graded_ndcg_at_k(top, ideal))
    print("Z_txt now", round(float(np.mean(now)), 3), "oracle order within top-20", round(float(np.mean(oracle)), 3))
    p = pl.read_csv(C.RES_DIR / "gold_per_query.csv")
    x = lambda s, c: p.filter(pl.col("system") == s).sort("qid")[c].to_numpy()
    for c in ("ndcg_primary", "ndcg_with_iso"):
        r = paired_bootstrap(x("Z_img", c), x("Z_txt", c), n=10000)
        print("Z_img", c, round(float(x("Z_img", c).mean()), 3), "Z_txt", round(float(x("Z_txt", c).mean()), 3), {k: round(r[k], 3) for k in ("delta", "ci_lo", "ci_hi")})
    zi = top_lists(pl.read_parquet(nbrs_path("Z_img")), depth=5)
    finds = [(q, c) for q in cands for c in zi.get(q, [])[:5] if gain.get((q, c), 0) >= 2]
    print("Z_img good finds in top-5", len(finds), "not in Z_txt top-20", sum(c not in z[q][:20] for q, c in finds))


def cost() -> None:
    rows = [json.loads(x) for x in (BANK / "rerank_raw.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    ok = [r for r in rows if r.get("ok")]
    i, o = sum(r["in"] for r in rows), sum(r["out"] for r in rows)
    usd = (i * 0.05 + o * 0.25) / 1e6
    print("raw", len(rows), "ok", len(ok), "ok unique", len({r["qid"] for r in ok}), "total usd", round(usd, 2), "output share", round(o * 0.25 / (i * 0.05 + o * 0.25), 3))
    print("mean out", round(np.mean([r["out"] for r in ok])), "mean in", round(np.mean([r["in"] for r in ok])), "mean visible chars", round(np.mean([len(r["text"]) for r in ok])))
    per = usd / max(len({r["qid"] for r in ok}), 1)
    print("usd per problem incl retries", round(per, 5), "KRW at 1350/1450", round(per * 1350, 2), round(per * 1450, 2), "stops", Counter(r.get("stop") for r in rows))


def bank_counts() -> None:
    b = pl.read_parquet(BANK / "items.parquet").select("id", "majorUnit")
    o = pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "n_chars")
    d = b.join(o, on="id", how="left").with_columns((pl.col("n_chars").fill_null(0) >= 20).alias("usable"))
    print("items", d.height, "usable", int(d["usable"].sum()), "unusable", d.height - int(d["usable"].sum()))
    print(d.group_by("majorUnit").agg(pl.len().alias("n"), (~pl.col("usable")).mean().round(3).alias("unusable_share")).sort("majorUnit").rows())
    if not (BANK / "rerank.parquet").exists():
        return
    r = pl.read_parquet(BANK / "rerank.parquet")
    print("rerank queries", r["qid"].n_unique())
    f = pl.read_parquet(BANK / "figures.parquet").select("id", "has_figure")
    has = r.filter((pl.col("grade") >= 2) & (pl.col("template") == 0)).select("qid").unique().with_columns(pl.lit(True).alias("analog"))
    q = r.select("qid").unique().join(has, on="qid", how="left").with_columns(pl.col("analog").fill_null(False))
    q = q.join(o, left_on="qid", right_on="id").join(f, left_on="qid", right_on="id", how="left").with_columns(pl.col("has_figure").fill_null(False))
    q = q.with_columns(pl.when(pl.col("n_chars") <= 50).then(pl.lit("20-50")).otherwise(pl.lit(">50")).alias("len"))
    print("no non-template analog", q.group_by("has_figure", "len").agg(pl.len().alias("n"), (~pl.col("analog")).mean().round(3).alias("none")).sort("has_figure", "len").rows())
    print("overall none", round(float((~q["analog"]).mean()), 3), "no grade>=2 at all", sum(g["grade"].max() < 2 for _, g in r.group_by("qid")))
    print("top5 template share", round(float(r.filter(pl.col("new_rank") <= 5)["template"].mean()), 3), "grades", r["grade"].value_counts().sort("grade").rows())


def confusion() -> None:
    lab = dict(pl.read_parquet(C.PILOT_DIR / "labels_claude.parquet").filter(pl.col("role") == "heldout").select("id", "method").iter_rows())
    alll = dict(pl.read_parquet(C.PILOT_DIR / "labels_claude.parquet").select("id", "method").iter_rows())
    a, b = "항등식 계수 비교", "곱셈공식의 변형"
    for s in ("Z_txt", "L_txt", "C_co24"):
        z = top_lists(pl.read_parquet(nbrs_path(s)), depth=5)
        out = {}
        for x, y in ((a, b), (b, a)):
            qs = [q for q, m in lab.items() if m == x and q in z]
            lab_c = [alll[c] for q in qs for c in z[q][:5] if c in alll]
            out[f"{x}->{y}"] = (len(qs), len(lab_c), round(lab_c.count(y) / max(len(lab_c), 1), 3), round(lab_c.count(x) / max(len(lab_c), 1), 3))
        print(s, out)
    print("classes with 합 or 합·곱:", [m for m in set(alll.values()) if "합" in m])


def openrouter() -> None:
    k = env_vars("OPENROUTER_APY_KEY")["OPENROUTER_APY_KEY"]
    for path in ("key", "credits"):
        r = requests.get(f"https://openrouter.ai/api/v1/{path}", headers={"Authorization": "Bearer " + k}, timeout=30)
        d = r.json().get("data", {}) if r.ok else {}
        print("openrouter", path, r.status_code, {x: d.get(x) for x in ("usage", "limit", "limit_remaining", "total_credits", "total_usage") if x in d})
    print("logged spend", round(sum(json.loads(x)["usd"] for x in (C.RES_DIR / "judge_openai_usage.jsonl").read_text(encoding="utf-8").splitlines()), 2))


if __name__ == "__main__":
    for f in (recall_and_oracle, cost, bank_counts, confusion, openrouter):
        print("==", f.__name__, flush=True)
        try:
            f()
        except Exception as x:
            print("FAILED", f.__name__, type(x).__name__, str(x)[:200])
