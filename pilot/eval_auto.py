"""Auto method-P@5 (plan section 6) for every system with a neighbour source, plus recall@24, power, text+image fusion.

python -m pilot.eval_auto [--run TAG=LABELS_FILE ...] [--power-from TAG]
Default runs: v3_PROVISIONAL=labels.parquet and v3m_PROVISIONAL=labels_v3m.parquet (heavy score matrices built once).
Labels: filter agree==True and method != "기타". Queries = held-out labelled items minus the frozen gold-candidate ids.
Candidates = labelled eligible items (unlabelled skipped = condensed list).
Systems with full score matrices (B_tag, BM25, Z_*, fusions) rank the whole eligible pool; C_co_pre / C_co / C_co24(_pre)
use their neighbour files (<=50 / <=30 / 24 rows). `method_p5_top24` truncates EVERY system to its first 24 rows before the
condensation (like-for-like with the 24-candidate hybrid baseline).
recall@24: R_q = labelled, eligible, same-method items; recall = |top24 & R_q| / |R_q| over queries with R_q non-empty;
hit24 = share of those queries with >= 1 same-method item in the top 24.
Output: results/pilot/auto_eval_<tag>.json (+ results/pilot/power.json for --power-from TAG).
"""
import argparse
import json
from collections import Counter

import numpy as np
import polars as pl

from pilot import baselines as B
from pilot import config as C
from pilot import metrics as M
from pilot import mgate

OTHER = "기타"
TOPN = 24
W_IMG = (0.2, 0.3, 0.5)
NBR_SYSTEMS = ("C_co_pre", "C_co", "C_co24_pre", "C_co24", "L_txt")  # L_txt: loaded only once nbrs_L_txt.parquet exists
DEFAULT_RUNS = {"claude_PROVISIONAL": "labels_claude.parquet", "v3m_PROVISIONAL": "labels_v3m.parquet"}


def gold_ids() -> set[str]:
    g = json.loads(C.GOLD_CANDS.read_text(encoding="utf-8"))
    return set(g["in_unit"]) | set(g.get("probes", []))


def load_labels(path) -> pl.DataFrame:
    lab = pl.read_parquet(path)
    return lab.filter(pl.col("agree") & (pl.col("method") != OTHER))


def zrow(S: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Per-row standardisation over finite entries (others stay -inf)."""
    out = np.full(S.shape, -np.inf, np.float32)
    for q in rows:
        f = np.isfinite(S[q])
        if f.sum() > 1:
            out[q, f] = (S[q, f] - S[q, f].mean()) / (S[q, f].std() + 1e-9)
    return out


def fuse_systems(full: dict[str, np.ndarray], tie: np.ndarray, rows: np.ndarray) -> dict[str, np.ndarray]:
    """Z_txt x Z_img fusions on `rows` (others -inf). Candidates without an image score fall back to Z_txt only
    (RRF contributes 0 for the missing channel; weighted cosines use Z_txt alone when the row or column has no image)."""
    zt, zi = full["Z_txt"], full["Z_img"]
    out: dict[str, np.ndarray] = {}
    rrf = np.full(zt.shape, -np.inf, np.float32)
    for q in rows:
        el = np.flatnonzero(np.isfinite(zt[q]))
        ranks = [B.rank_in(zt[q, el], tie[el])]
        have = np.isfinite(zi[q, el])
        if have.any():
            r = np.full(len(el), np.inf)
            r[have] = B.rank_in(zi[q, el][have], tie[el][have])
            ranks.append(r)  # 1/(k+inf) = 0
        rrf[q, el] = B.rrf_fuse(ranks)
    out["RRF_txt_img"] = rrf
    zt_z, zi_z = zrow(zt, rows), zrow(zi, rows)
    for tag, (a, b) in {"cos": (zt, zi), "cosz": (zt_z, zi_z)}.items():
        for w in W_IMG:
            S = np.full(zt.shape, -np.inf, np.float32)
            for q in rows:
                el = np.isfinite(a[q])
                both = el & np.isfinite(b[q])
                S[q, el] = a[q, el]
                S[q, both] = (1 - w) * a[q, both] + w * b[q, both]
            out[f"{tag}_w{w}"] = S
    return out


class Context:
    """Heavy, label-independent objects, built once."""

    def __init__(self) -> None:
        self.df = B.load()
        self.ids = self.df["id"].to_list()
        self.pos = {i: k for k, i in enumerate(self.ids)}
        self.tie = B.tie_hash(self.df)
        near, _ = B.near_copy_matrix(self.df["text"].to_list())
        self.E = B.eligibility(self.df, near)
        raw = B.raw_scores(self.df)
        self.full = {k: B.mask(v, self.E) for k, v in raw.items() if not k.startswith("_")}
        rows = np.flatnonzero((self.df["role"] == "heldout").to_numpy())
        self.fused = fuse_systems(self.full, self.tie, rows)
        self.full.update(self.fused)
        _, D, Q = mgate.load_emb()
        self.extra = mgate.eval_systems(self.df, D, Q, self.E, self.tie, rows)  # F_sol, F_sol_mask64 (label-independent); M_cls is built per label set
        self.full.update(self.extra)
        from pilot.catalogue import eligible
        self.has_sol = set(eligible()["id"])
        self.nbrs = {n: B.system_lists(n) for n in NBR_SYSTEMS if (C.PILOT_DIR / f"nbrs_{n}.parquet").exists()}
        self.heldout = set(self.df.filter(pl.col("role") == "heldout")["id"])


def evaluate(ctx: Context, tag: str, labels_path) -> dict:
    lab = load_labels(labels_path)
    method_of = dict(zip(lab["id"], lab["method"]))
    gold = gold_ids()
    queries = [q for q in method_of if q in ctx.heldout and q not in gold]
    ids, pos = ctx.ids, ctx.pos
    ranked: dict[str, dict[str, list[str]]] = {}
    stem = str(labels_path).rsplit("\\", 1)[-1].rsplit("/", 1)[-1].removesuffix(".parquet")
    if not (C.PILOT_DIR / f"m_cls_pred_{stem}.parquet").exists():
        mgate.cls_all(stem + ".parquet")
    _, D, Q = mgate.load_emb()
    m_cls = mgate.m_cls_matrix(ctx.df, D, Q, ctx.E, stem)
    # M_gate in the auto-eval == M_cls: the query label is the classifier's (using q's own solution label would be circular)
    fulls = {**ctx.full, "M_cls": m_cls, "M_gate": m_cls}
    extra_names = list(ctx.extra) + ["M_cls", "M_gate"]
    for name, S in fulls.items():
        ranked[name] = {q: [ids[c] for c in B.top_idx(S[pos[q]], ctx.tie, S.shape[1])] for q in queries}
    for name, lists in ctx.nbrs.items():
        ranked[name] = {q: [c for c, _ in lists.get(q, [])] for q in queries}
    by_method: dict[str, set[str]] = {}
    for i, m in method_of.items():
        by_method.setdefault(m, set()).add(i)
    rel = {q: {c for c in by_method[method_of[q]] if c != q and ctx.E[pos[q], pos[c]]} for q in queries}
    n_elig = {q: int(ctx.E[pos[q]].sum()) for q in queries}
    out = {"tag": tag, "labels": str(labels_path), "n_queries": len(queries), "n_labelled_candidates": len(method_of),
           "n_methods": lab["method"].n_unique(), "systems": {},
           "query_workbooks": ctx.df.filter(pl.col("id").is_in(queries))["workbookId"].str.slice(0, 4).value_counts().to_dicts()}
    scores: dict[str, list[float]] = {}
    for name, rk in ranked.items():
        sc, ns, sc24, rec, hit = [], [], [], [], []
        for q in queries:
            v, n = M.method_p_at_5(rk[q], method_of, method_of[q])
            sc.append(v)
            ns.append(n)
            sc24.append(M.method_p_at_5(rk[q][:TOPN], method_of, method_of[q])[0])
            r = M.recall_at_n(rk[q], rel[q], TOPN)
            if r is not None:
                rec.append(r)
                hit.append(float(r > 0))
        scores[name] = sc
        sol = np.array([q in ctx.has_sol for q in queries])
        by_sol = {k: {"n": int(m.sum()), "p5": round(float(np.mean(np.array(sc)[m])), 4) if m.any() else None}
                  for k, m in (("yes", sol), ("no", ~sol))}
        out["systems"][name] = {"p5_by_query_has_solution": by_sol,
            "method_p5": round(float(np.mean(sc)), 4), "method_p5_top24": round(float(np.mean(sc24)), 4),
            "recall24": round(float(np.mean(rec)), 4), "hit24": round(float(np.mean(hit)), 4), "n_recall_queries": len(rec),
            "n_zero_labelled": int(sum(n == 0 for n in ns)), "n_short_lt5": int(sum(n < 5 for n in ns)),
            "mean_n_used": round(float(np.mean(ns)), 2)}
    cnt = Counter(method_of.values())
    out["chance_same_method"] = round(float(np.mean([(cnt[method_of[q]] - 1) / (len(method_of) - 1) for q in queries])), 4)
    out["chance_recall24_random"] = round(float(np.mean([TOPN / n_elig[q] for q in queries if rel[q]])), 4)
    out["mean_relevant_per_query"] = round(float(np.mean([len(rel[q]) for q in queries])), 1)
    main_sys = [n for n in scores if n not in ctx.fused and n not in extra_names]
    for ref in ("C_co", "C_co24"):
        if ref in scores:
            out[f"delta_vs_{ref}"] = {n: M.paired_bootstrap(scores[n], scores[ref]) for n in main_sys if n != ref}
    out["delta_vs_Z_txt"] = {n: M.paired_bootstrap(scores[n], scores["Z_txt"]) for n in extra_names}
    out["note_has_solution"] = ("auto labels come from solutions: every labelled query has a solution block, so the 'no' stratum is empty "
                                "by construction; F_sol, M_cls and the auto metric itself are biased toward solution-derived signals")
    # text+image fusion
    zt, zi = np.array(scores["Z_txt"]), np.array(scores["Z_img"])
    fus = {k: round(float(np.mean(scores[k])), 4) for k in ctx.fused}
    best = max(fus, key=fus.get)
    gain = fus[best] - float(zt.mean())
    out["fusion"] = {"Z_txt": round(float(zt.mean()), 4), "Z_img": round(float(zi.mean()), 4),
                     "oracle5_best_of_txt_img": round(float(np.maximum(zt, zi).mean()), 4), "variants": fus,
                     "best_variant": best, "best_gain_over_Z_txt": round(gain, 4),
                     "best_gain_paired_bootstrap": M.paired_bootstrap(scores[best], scores["Z_txt"]),
                     "decision": "drop image channel candidate" if gain < 0.05 else "image channel kept (gain >= 0.05)"}
    # power: SD of per-query paired differences
    pw: dict = {"n_queries": len(queries)}
    for ref in ("C_co", "C_co24"):
        if ref not in scores:
            continue
        d = zt - np.array(scores[ref])
        sd = float(d.std(ddof=1))
        pw[f"Z_txt_minus_{ref}"] = {"mean_diff": round(float(d.mean()), 4), "sd_diff": round(sd, 4),
                                    "mdd_n42": round(M.mdd_paired(sd, 42), 4), "mdd_n120": round(M.mdd_paired(sd, 120), 4)}
    pw["assumptions"] = "paired t, alpha 0.05 two-sided, power 0.8 (exact non-central t); SD from this auto-eval's per-query method-P@5"
    out["power"] = pw
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", help="TAG=labels file name in data/pilot (repeatable)")
    ap.add_argument("--power-from", default="v3m_PROVISIONAL")
    a = ap.parse_args()
    runs = dict(r.split("=", 1) for r in a.run) if a.run else DEFAULT_RUNS
    ctx = Context()
    C.RES_DIR.mkdir(parents=True, exist_ok=True)
    for tag, fn in runs.items():
        out = evaluate(ctx, tag, C.PILOT_DIR / fn)
        p = C.RES_DIR / f"auto_eval_{tag}.json"
        p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[{tag}] queries={out['n_queries']} labelled_cands={out['n_labelled_candidates']} methods={out['n_methods']} "
              f"chance={out['chance_same_method']} chance_recall24={out['chance_recall24_random']}")
        for n, v in out["systems"].items():
            print(f"  {n:14s} p5={v['method_p5']:.3f} p5@24={v['method_p5_top24']:.3f} rec24={v['recall24']:.3f} "
                  f"hit24={v['hit24']:.3f} short={v['n_short_lt5']}")
        print("  fusion", json.dumps(out["fusion"], ensure_ascii=False))
        print("  power", json.dumps(out["power"], ensure_ascii=False))
        if tag == a.power_from:
            (C.RES_DIR / "power.json").write_text(json.dumps({"labels": fn, "tag": tag, **out["power"]}, indent=1), encoding="utf-8")
        print("wrote", p)


if __name__ == "__main__":
    main()
