"""L_txt auto-eval with and without the L_txt TRAINING items as candidates (provisional dev metric on labels_claude).

python -m pilot.eval_heldout build      # emb/L_txt(.q).npy -> nbrs_L_txt.parquet (same format as nbrs_Z_txt)
python -m pilot.eval_heldout eval       # method-P@5 for L_txt, Z_txt, C_co, F_sol, M_gate: all candidates and HELD-OUT-only candidates;
                                        # merges the result into results/pilot/auto_eval_claude_Ltxt_PROVISIONAL.json (key "heldout_vs_all")

Training items = labelled items with role == "train" (the 910 items the triplets are drawn from). The same exclusion is applied to every
system, so only the candidate pool changes. Queries are the held-out queries of eval_auto (never training items).
"""
import json
import sys
from typing import Mapping, Sequence

import numpy as np
import polars as pl

from pilot import baselines as B
from pilot import config as C
from pilot import eval_auto as EA
from pilot import metrics as M
from pilot import mgate

LABELS = "labels_claude.parquet"
OUT_NAME = "auto_eval_claude_Ltxt_PROVISIONAL.json"
SYSTEMS = ("L_txt", "Z_txt", "C_co", "F_sol", "M_gate")
SC3_MARGIN = 0.05


def method_p5_scores(ranked: Mapping[str, Sequence[str]], queries: Sequence[str], method_of: Mapping[str, str],
                     exclude: frozenset | set = frozenset()) -> list[float]:
    """Per-query method-P@5 with the ids in `exclude` removed from every candidate list before the top-5 labelled slots are taken."""
    return [M.method_p_at_5([c for c in ranked[q] if c not in exclude], method_of, method_of[q])[0] for q in queries]


def summarise(scores: Mapping[str, list[float]]) -> dict:
    """Means, paired bootstrap L_txt - Z_txt and L_txt - C_co, and the SC3 verdict (L >= max(Z_txt, C_co) + 0.05)."""
    means = {k: round(float(np.mean(v)), 4) for k, v in scores.items()}
    out = {"method_p5": means,
           "delta_L_txt_minus_Z_txt": M.paired_bootstrap(scores["L_txt"], scores["Z_txt"]),
           "delta_L_txt_minus_C_co": M.paired_bootstrap(scores["L_txt"], scores["C_co"])}
    need = max(means["Z_txt"], means["C_co"]) + SC3_MARGIN
    out["SC3"] = {"threshold": round(need, 4), "L_txt": means["L_txt"], "pass": bool(means["L_txt"] >= need)}
    return out


def build_nbrs_L_txt() -> None:
    df = B.load()
    ids = df["id"].to_list()
    assert (B.EMB / "ids.txt").read_text(encoding="utf-8").split("\n") == ids, "emb/ids.txt order differs from items"
    D, Q = np.load(B.EMB / "L_txt.npy"), np.load(B.EMB / "L_txt.q.npy")
    assert D.shape[0] == Q.shape[0] == len(ids) and np.isfinite(D).all() and np.isfinite(Q).all()
    near, _ = B.near_copy_matrix(df["text"].to_list())
    S = B.mask((Q @ D.T).astype(np.float32), B.eligibility(df, near))
    mgate.write_nbrs("L_txt", S, ids, B.tie_hash(df))
    print("wrote nbrs_L_txt.parquet", D.shape)


def run() -> dict:
    ctx = EA.Context()
    lab = EA.load_labels(C.PILOT_DIR / LABELS)
    method_of = dict(zip(lab["id"], lab["method"]))
    train_ids = frozenset(lab.filter(pl.col("role") == "train")["id"])
    gold = EA.gold_ids()
    queries = [q for q in method_of if q in ctx.heldout and q not in gold]
    assert not (set(queries) & train_ids)
    ids, pos = ctx.ids, ctx.pos
    D, Q = np.load(B.EMB / "L_txt.npy"), np.load(B.EMB / "L_txt.q.npy")
    _, Dz, Qz = mgate.load_emb()
    m_cls = mgate.m_cls_matrix(ctx.df, Dz, Qz, ctx.E, LABELS.removesuffix(".parquet"))
    full = {"L_txt": B.mask((Q @ D.T).astype(np.float32), ctx.E), "Z_txt": ctx.full["Z_txt"], "F_sol": ctx.full["F_sol"], "M_gate": m_cls}
    ranked = {n: {q: [ids[c] for c in B.top_idx(S[pos[q]], ctx.tie, S.shape[1])] for q in queries} for n, S in full.items()}
    ranked["C_co"] = {q: [c for c, _ in ctx.nbrs["C_co"].get(q, [])] for q in queries}  # depth-50 list of the hybrid baseline
    views = {"all_candidates": frozenset(), "heldout_candidates_only": train_ids}
    out = {"n_queries": len(queries), "n_train_items_excluded": len(train_ids), "n_heldout_labelled_candidates": len(method_of) - len(train_ids)}
    pool = {q: [c for c in ranked["Z_txt"][q] if c not in train_ids and c in method_of] for q in queries}  # eligible held-out labelled candidates
    n_cand = np.array([len(pool[q]) for q in queries])
    n_rel = np.array([sum(method_of[c] == method_of[q] for c in pool[q]) for q in queries])
    keep = [q for q, r in zip(queries, n_rel) if r > 0]
    out["heldout_pool"] = {"eligible_heldout_labelled_per_query_mean": round(float(n_cand.mean()), 1),
                           "median": int(np.median(n_cand)), "min": int(n_cand.min()), "max": int(n_cand.max()),
                           "queries_with_no_same_method_heldout_candidate": int((n_rel == 0).sum()),
                           "queries_with_fewer_than_5_heldout_candidates": int((n_cand < 5).sum()),
                           "note": "held-out items sit in few clusters, so most are ineligible (same sib_cluster/dup) for a given query: the held-out-only "
                                   "pool is tiny and the absolute level is dominated by pool availability. Compare systems, not levels. C_co is a depth-50 "
                                   "list: after dropping training items it keeps few labelled candidates, so its held-out score is biased DOWN."}
    for view, ex in views.items():
        out[view] = summarise({n: method_p5_scores(ranked[n], queries, method_of, ex) for n in SYSTEMS})
        out[view]["n_zero_labelled_queries"] = {n: int(sum(M.method_p_at_5([c for c in ranked[n][q] if c not in ex], method_of, method_of[q])[1] == 0
                                                          for q in queries)) for n in SYSTEMS}
    out["heldout_candidates_only_queries_with_relevant_heldout"] = {
        "n_queries": len(keep), **summarise({n: method_p5_scores(ranked[n], keep, method_of, train_ids) for n in SYSTEMS})}
    return out


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if cmd == "build":
        build_nbrs_L_txt()
        return
    res = run()
    p = C.RES_DIR / OUT_NAME
    full = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    full["heldout_vs_all"] = res
    p.write_text(json.dumps(full, indent=1, ensure_ascii=False), encoding="utf-8")
    print("pool", res["heldout_pool"])
    for view in ("all_candidates", "heldout_candidates_only", "heldout_candidates_only_queries_with_relevant_heldout"):
        r = res[view]
        print(view, r["method_p5"], "dL-Z", {k: round(v, 3) for k, v in r["delta_L_txt_minus_Z_txt"].items()},
              "dL-C", {k: round(v, 3) for k, v in r["delta_L_txt_minus_C_co"].items()}, "SC3", r["SC3"])
    print("wrote", p)


if __name__ == "__main__":
    main()
