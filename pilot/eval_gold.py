"""Gold evaluation (plan P7, prereg v2 + judge_protocol_v2_1.md). Pure functions + CLI.

Judgments table (one row per judged (qid, cid)): qid, cid, a, b, c (nullable), isomorph (bool), copy (bool).
final = mean(a, b); if |a-b| >= 2 the third pass c is required and final = median(a, b, c).
Views: PRIMARY = isomorph OR copy -> gain 0 (slot kept, list not condensed); WITH_ISO = only copy -> gain 0.
Gain = final (linear 0..3). IDCG@5 = top-5 of ALL judged candidates of the query in the same view.
Binary relevant = gain >= 2 (zeroed slots are never relevant). Delta is over the in-unit queries passed in; probes are not scored.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from pilot import config as C
from pilot.metrics import graded_ndcg_at_k, paired_bootstrap

REL = 2.0
VIEWS = ("primary", "with_iso")
NOPAIR = (0.0, 0.0, False, False)  # (gain, final, copy, isomorph) of an unjudged slot


def final_grades(j: pl.DataFrame) -> pl.DataFrame:
    """Add `final`. Needs a and b for every row and c wherever |a-b| >= 2."""
    if j.filter(pl.col("a").is_null() | pl.col("b").is_null()).height:
        raise ValueError("every judged pair needs grades a and b")
    need = j.filter(((pl.col("a") - pl.col("b")).abs() >= 2) & pl.col("c").is_null())
    if need.height:
        raise ValueError(f"{need.height} pairs with |A-B|>=2 lack the third pass c")
    med = pl.concat_list("a", "b", "c").list.eval(pl.element().drop_nulls().median()).list.first()
    return j.with_columns(pl.when((pl.col("a") - pl.col("b")).abs() >= 2).then(med).otherwise((pl.col("a") + pl.col("b")) / 2).alias("final"))


def view_gain(j: pl.DataFrame, view: str) -> pl.DataFrame:
    """Add `gain` for the view ('primary' or 'with_iso')."""
    zero = pl.col("copy") | (pl.col("isomorph") if view == "primary" else pl.lit(False))
    return j.with_columns(pl.when(zero).then(0.0).otherwise(pl.col("final")).alias("gain"))


def weighted_kappa(x, y) -> float | None:
    """Quadratic-weighted kappa for numeric grades: 1 - mean((x-y)^2) / mean over all pairs (x_i - y_j)^2. None if degenerate."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2:
        return None
    exp = float(((x[:, None] - y[None, :]) ** 2).mean())
    return None if exp == 0 else float(1 - ((x - y) ** 2).mean() / exp)


def top_lists(nbrs: pl.DataFrame, depth: int = 5) -> dict[str, list[str]]:
    """qid -> cids in rank order (top `depth`)."""
    out: dict[str, list[str]] = {}
    for q, c in nbrs.filter(pl.col("rank") <= depth).sort("qid", "rank").select("qid", "cid").iter_rows():
        out.setdefault(q, []).append(c)
    return out


def _index(j: pl.DataFrame, view: str) -> dict[str, dict[str, tuple]]:
    by_q: dict[str, dict[str, tuple]] = {}
    for q, c, g, f, cp, iso in view_gain(j, view).select("qid", "cid", "gain", "final", "copy", "isomorph").iter_rows():
        by_q.setdefault(q, {})[c] = (g, f, cp, iso)
    return by_q


def _per_query(j: pl.DataFrame, lists: dict[str, dict[str, list[str]]], qids: list[str], allowed: set[str] | None = None) -> pl.DataFrame:
    """One row per (system, query): ndcg/p5 in both views + judged share, copies and isomorphs in the top-5.
    allowed = candidate ids kept (others get gain 0 and leave the ideal pool); used for the seen/unseen split."""
    idx = {v: _index(j, v) for v in VIEWS}
    rows = []
    for system, ls in lists.items():
        for q in qids:
            ranked = ls.get(q, [])[:5]
            row = {"system": system, "qid": q, "n_top": len(ranked)}
            for v in VIEWS:
                pool = {c: t for c, t in idx[v].get(q, {}).items() if allowed is None or c in allowed}
                gains = [pool.get(c, NOPAIR)[0] for c in ranked]
                row[f"ndcg_{v}"] = graded_ndcg_at_k(gains, [t[0] for t in pool.values()])
                row[f"p5_{v}"] = sum(g >= REL for g in gains) / 5
            pool = idx["primary"].get(q, {})
            row["judged5"] = sum(c in pool for c in ranked) / max(len(ranked), 1)
            row["copy5"] = sum(pool.get(c, NOPAIR)[2] for c in ranked)
            row["iso5"] = sum(pool.get(c, NOPAIR)[3] for c in ranked)
            rows.append(row)
    return pl.DataFrame(rows)


def evaluate(j: pl.DataFrame, lists: dict[str, dict[str, list[str]]], in_unit: list[str], star: str = "L_txt",
             seen: set[str] | None = None, n_boot: int = 10000) -> tuple[dict, pl.DataFrame]:
    """(summary, per-query frame). `j` must already carry `final` (see final_grades). Paired bootstrap Delta = star - each other system."""
    pq = _per_query(j, lists, in_unit)
    res: dict = {"n_queries": len(in_unit), "queries_without_judgments": len(set(in_unit) - set(j["qid"].to_list())),
                 "systems": {}, "delta": {}}
    for s in lists:
        d = pq.filter(pl.col("system") == s)
        res["systems"][s] = {
            **{f"{m}_{v}": float(d[f"{m}_{v}"].mean()) for m in ("ndcg", "p5") for v in VIEWS},
            "judged_at5": float(d["judged5"].mean()),
            "copy_rate_top5": float(d["copy5"].sum() / max(d["n_top"].sum(), 1)),
            "isomorph_rate_top5": float(d["iso5"].sum() / max(d["n_top"].sum(), 1))}
    if star in lists:
        a_ = {v: pq.filter(pl.col("system") == star).sort("qid") for v in VIEWS}
        for s in lists:
            if s != star:
                b_ = pq.filter(pl.col("system") == s).sort("qid")
                res["delta"][s] = {v: paired_bootstrap(a_[v][f"ndcg_{v}"].to_numpy(), b_[f"ndcg_{v}"].to_numpy(), n=n_boot) for v in VIEWS}
    if seen is not None:
        every = set(j["cid"].to_list())
        res["seen_split"] = {}
        for name, allowed in (("seen", seen & every), ("unseen", every - seen)):
            d = _per_query(j, lists, in_unit, allowed)
            res["seen_split"][name] = {s: {f"ndcg_{v}": float(d.filter(pl.col("system") == s)[f"ndcg_{v}"].mean()) for v in VIEWS}
                                       for s in lists}
    return res, pq


def spot_check(user: dict[tuple[str, str], float], j: pl.DataFrame, lists: dict[str, dict[str, list[str]]], star: str = "L_txt",
               baseline: str = "C_co") -> dict:
    """Prereg decision 3. user = {(qid, cid): grade 0..3} on the union of star and baseline top-5 of ~8 queries.
    kappa(user, final judge grade); Delta(star - baseline) on the graded queries once with user grades and once with judge
    grades (primary view: judge flags copy/isomorph also zero the user's grade). cap_weak_go = kappa < 0.4 (or undefined) or
    sign flip of Delta."""
    jp = view_gain(j, "primary").select("qid", "cid", "final", "gain", (pl.col("copy") | pl.col("isomorph")).alias("zero"))
    meta = {(q, c): (f, g, z) for q, c, f, g, z in jp.iter_rows()}
    keys = [k for k in user if k in meta]
    kappa = weighted_kappa([user[k] for k in keys], [meta[k][0] for k in keys])
    gains = {"user": {k: 0.0 if meta[k][2] else float(user[k]) for k in keys}, "judge": {k: meta[k][1] for k in keys}}
    qs = sorted({k[0] for k in keys})
    delta = {}
    for who, gm in gains.items():
        nd = {}
        for s in (star, baseline):
            nd[s] = np.mean([graded_ndcg_at_k([gm.get((q, c), 0.0) for c in lists[s].get(q, [])[:5]],
                                              [g for (qq, _), g in gm.items() if qq == q]) for q in qs]) if qs else 0.0
        delta[who] = float(nd[star] - nd[baseline])
    flip = bool(np.sign(delta["user"]) != np.sign(delta["judge"]))
    return {"n_pairs": len(keys), "n_queries": len(qs), "kappa": kappa, "delta_user": delta["user"], "delta_judge": delta["judge"],
            "sign_flip": flip, "cap_weak_go": bool(kappa is None or kappa < 0.4 or flip)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judgments", default=str(C.ROOT / "data" / "gold" / "gold_judgments.parquet"))
    ap.add_argument("--out", default=str(C.ROOT / "results" / "gold_eval.json"))
    ap.add_argument("--per-query", default=str(C.RES_DIR / "gold_per_query.csv"))
    a = ap.parse_args()
    from pilot.pools import SYSTEMS, nbrs_path
    cands = json.loads(C.GOLD_CANDS.read_text(encoding="utf-8"))
    j = final_grades(pl.read_parquet(a.judgments))
    lists = {s: top_lists(pl.read_parquet(nbrs_path(s))) for s in SYSTEMS}
    trip = pl.read_parquet(C.PILOT_DIR / "triplets.parquet")
    seen = set(trip["aid"]) | set(trip["pid"]) | set(trip["nid"])
    res, pq = evaluate(j, lists, cands["primary_36"], seen=seen)
    res["sc4_kappa_AB"] = weighted_kappa(j["a"].to_numpy(), j["b"].to_numpy())
    res["third_pass_share"] = float(j.filter((pl.col("a") - pl.col("b")).abs() >= 2).height / max(j.height, 1))
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    pq.write_csv(a.per_query)
    print(json.dumps({"sc4_kappa_AB": res["sc4_kappa_AB"], "n_pairs": j.height}))


if __name__ == "__main__":
    main()
