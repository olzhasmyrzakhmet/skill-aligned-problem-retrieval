"""M_cls / M_gate (label-gated retrieval) and F_sol (problem + solution RRF) - plan v1.3.1 add-ons, REPORT 2026-11-02 section 4.

python -m pilot.mgate cls [labels_file]   # default labels_claude.parquet; train M_cls on TRAIN (5-fold CV for C), write m_cls_pred.parquet, results/pilot/m_cls.json,
                              # nbrs_M_cls.parquet, nbrs_M_gate.parquet
python -m pilot.mgate fsol    # needs emb/S_sol.npy (kernel solemb): nbrs_F_sol.parquet

Definitions (frozen in results/pilot/prereg.json):
  M_cls   : multinomial LogReg (class_weight balanced; C by 5-fold StratifiedGroupKFold(sib_cluster) CV accuracy on TRAIN agreed
            non-other items) on frozen Z_txt DOCUMENT embeddings -> predicted method + max-prob.
  label(c): c's own agreed (agree==True, method != other) label if it has one, else the M_cls prediction.
  M_gate  : query label = q's own agreed label if any else the M_cls prediction. Eligible candidates with label == label(q) first,
            ranked by Z_txt cosine, then the rest by Z_txt cosine. Abstention score = M_cls max-prob (1.0 when the label is q's own).
  M_cls (system, for the auto-eval): same as M_gate but the query label is ALWAYS the classifier's (own label = circular there).
  F_sol   : (v2, 2026-11-02) RRF(k=60) of the Z_txt rank (whole eligible pool) and the S_sol rank (document-side embedding of the linked
            solution block) among eligible candidates that have a block, rescaled to the pool (rank * n_pool / n_holders). A candidate or
            query WITHOUT a block takes its own Z_txt rank in the S_sol slot (neutral). v1 (extra RRF term only for block-holders) is retired.
"""
import json
import sys

import numpy as np
import polars as pl

from pilot import baselines as B
from pilot import config as C

OTHER = "기타"
C_GRID = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
GATE_BONUS = 4.0  # > range of cosine (2): label match always outranks any non-match
RRF_K = 60


def load_emb() -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """items(+OCR text) and Z_txt document / query embeddings, rows aligned to df['id'] (asserted)."""
    df = B.load()
    ids = (B.EMB / "ids.txt").read_text(encoding="utf-8").split("\n")
    assert ids == df["id"].to_list(), "emb/ids.txt order differs from items"
    return df, np.load(B.EMB / "Z_txt.npy"), np.load(B.EMB / "Z_txt.q.npy")


def own_labels(labels_file: str = "labels_claude.parquet") -> dict[str, str]:
    lab = pl.read_parquet(C.PILOT_DIR / labels_file).filter(pl.col("agree") & (pl.col("method") != OTHER))
    return dict(zip(lab["id"], lab["method"]))


def tune_and_fit(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0):
    """C by 5-fold StratifiedGroupKFold CV accuracy (groups = sib_cluster, so siblings never straddle folds).
    Returns (fitted model, best C, {C: (acc, macro_f1)}, OOF predictions at best C)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    res, oof = {}, {}
    for c in C_GRID:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
        p = cross_val_predict(clf, X, y, cv=cv, groups=groups)
        res[c] = (float(accuracy_score(y, p)), float(f1_score(y, p, average="macro")))
        oof[c] = p
    best = max(res, key=lambda c: (res[c][0], -c))
    model = LogisticRegression(C=best, class_weight="balanced", max_iter=2000).fit(X, y)
    return model, best, res, oof[best]


def per_class(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import precision_recall_fscore_support
    labs = sorted(set(y) | set(p))
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=labs, zero_division=0)
    return {l: {"precision": round(float(a), 3), "recall": round(float(b), 3), "n_true": int(s),
                "n_pred": int((p == l).sum())} for l, a, b, s in zip(labs, pr, rc, sup)}


def gate_matrix(cos: np.ndarray, E: np.ndarray, q_label: np.ndarray, c_label: np.ndarray) -> np.ndarray:
    """Eligible candidates whose label equals the query's label first (by cosine), then the rest (by cosine); -inf elsewhere."""
    match = q_label[:, None] == c_label[None, :]
    return np.where(E, cos + GATE_BONUS * match, -np.inf).astype(np.float32)


def f_sol_matrix(zt: np.ndarray, ssol: np.ndarray, has_q: np.ndarray, E: np.ndarray, tie: np.ndarray,
                 rows: np.ndarray, has_c: np.ndarray | None = None) -> np.ndarray:
    """F_sol v2 on `rows` (others -inf). zt = Z_txt score matrix (query x doc), ssol = S_sol cosine matrix (valid where both have a
    block). has_q / has_c = which items have a block as query / as candidate (has_c defaults to has_q).
    score(c) = 1/(k + r_txt(c)) + 1/(k + r_sol(c)) over the eligible pool, where r_sol is the S_sol rank among the block-holding
    candidates RESCALED to the pool (rank * n_pool / n_holders, so 36 % coverage does not make block-holders look denser) and a
    candidate / query WITHOUT a block takes its own Z_txt rank as r_sol (missing 해설 is neutral: never a bonus, never a penalty)."""
    has_c = has_q if has_c is None else has_c
    S = np.full(zt.shape, -np.inf, np.float32)
    for q in rows:
        el = np.flatnonzero(E[q])
        r_txt = B.rank_in(zt[q, el], tie[el])
        r_sol = r_txt.astype(np.float64)
        if has_q[q]:
            both = has_c[el]
            if both.any():
                r_sol[both] = B.rank_in(ssol[q, el[both]], tie[el[both]]) * (len(el) / both.sum())
        S[q, el] = 1.0 / (RRF_K + r_txt) + 1.0 / (RRF_K + r_sol)
    return S


def solution_cosine(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(N x N S_sol cosine with zeros where a block is missing, has_block mask), from emb/S_sol.npy + emb/ids_sol.txt."""
    Z = np.load(B.EMB / "S_sol.npy")
    sid = (B.EMB / "ids_sol.txt").read_text(encoding="utf-8").split("\n")
    assert len(sid) == len(Z)
    pos = {i: k for k, i in enumerate(sid)}
    ids = df["id"].to_list()
    X = np.zeros((len(ids), Z.shape[1]), np.float32)
    has = np.zeros(len(ids), bool)
    for r, i in enumerate(ids):
        if i in pos:
            X[r], has[r] = Z[pos[i]], True
    return (X @ X.T).astype(np.float32), has


def write_nbrs(name: str, S: np.ndarray, ids: list[str], tie: np.ndarray, extra: dict | None = None) -> None:
    """nbrs_<name>.parquet: depth-50 lists for every item; `extra` = {column: per-query array} appended (e.g. abstention score)."""
    d = B.to_nbrs(S, ids, tie, np.arange(len(ids)))
    if extra:
        qpos = {i: k for k, i in enumerate(ids)}
        for col, arr in extra.items():
            d = d.with_columns(pl.Series(col, [float(arr[qpos[q]]) for q in d["qid"]], dtype=pl.Float32))
    d.write_parquet(C.PILOT_DIR / f"nbrs_{name}.parquet")


def m_cls_matrix(df: pl.DataFrame, D: np.ndarray, Q: np.ndarray, E: np.ndarray, stem: str) -> np.ndarray:
    """M_cls score matrix (classifier-only query labels) for the label set `stem` (needs m_cls_pred_<stem>.parquet)."""
    ids = df["id"].to_list()
    pr = pl.read_parquet(C.PILOT_DIR / f"m_cls_pred_{stem}.parquet")
    assert pr["id"].to_list() == ids
    pred = pr["pred"].to_numpy()
    cand_lab = np.array([o if o is not None else p for o, p in zip(pr["own"], pred)])
    return gate_matrix((Q @ D.T).astype(np.float32), E, pred, cand_lab)


def eval_systems(df: pl.DataFrame, D: np.ndarray, Q: np.ndarray, E: np.ndarray, tie: np.ndarray, rows: np.ndarray) -> dict:
    """Label-independent full score matrices for the auto-eval: F_sol and the coverage-realistic F_sol_mask64
    (a random 64% of candidates lose their block, seed 0 -> 36% coverage like the real bank)."""
    out = {}
    if (B.EMB / "S_sol.npy").exists():
        cos = (Q @ D.T).astype(np.float32)
        ssol, has = solution_cosine(df)
        out["F_sol"] = f_sol_matrix(cos, ssol, has, E, tie, rows)
        keep = np.random.default_rng(0).random(len(ids := df["id"].to_list())) < 0.36
        out["F_sol_mask64"] = f_sol_matrix(cos, ssol, has, E, tie, rows, has_c=has & keep)
    return out


def cls_all(labels_file: str = "labels_claude.parquet") -> dict:
    stem = labels_file.removesuffix(".parquet")
    df, D, Q = load_emb()
    ids = df["id"].to_list()
    own = own_labels(labels_file)
    tr = np.array([(r == "train") and (i in own) for i, r in zip(ids, df["role"])])
    X, y = D[tr], np.array([own[i] for i, t in zip(ids, tr) if t])
    groups = df.filter(pl.Series(tr))["sib_cluster"].to_numpy()
    model, best, grid, oof = tune_and_fit(X, y, groups)
    proba = model.predict_proba(D)
    pred = model.classes_[proba.argmax(1)]
    maxp = proba.max(1)
    # held-out accuracy (reported, NOT used for any choice)
    ho = np.array([(r == "heldout") and (i in own) for i, r in zip(ids, df["role"])])
    yh = np.array([own[i] for i, t in zip(ids, ho) if t])
    acc_h = float((pred[ho] == yh).mean())
    maj = max(set(y), key=list(y).count)
    out = {"labels": labels_file, "n_train": int(tr.sum()), "n_heldout_labelled": int(ho.sum()), "classes": sorted(set(y)),
           "C_grid_cv": {str(c): {"acc": round(a, 4), "macro_f1": round(f, 4)} for c, (a, f) in grid.items()},
           "best_C": best, "cv_accuracy": round(grid[best][0], 4), "cv_macro_f1": round(grid[best][1], 4),
           "cv_scheme": "StratifiedGroupKFold(5, shuffle, seed 0), groups = sib_cluster, TRAIN agreed non-other only",
           "majority_baseline_train": round(float((y == maj).mean()), 4),
           "heldout_accuracy_REPORT_ONLY": round(acc_h, 4),
           "per_class_cv_oof": per_class(y, oof), "per_class_heldout": per_class(yh, pred[ho]),
           "maxprob_mean_heldout": round(float(maxp[ho].mean()), 3),
           "maxprob_correct_vs_wrong_heldout": [round(float(maxp[ho][pred[ho] == yh].mean()), 3),
                                                round(float(maxp[ho][pred[ho] != yh].mean()), 3)]}
    pl.DataFrame({"id": ids, "pred": pred, "maxprob": maxp.astype(np.float32),
                  "own": [own.get(i) for i in ids], "role": df["role"].to_list()}).write_parquet(C.PILOT_DIR / f"m_cls_pred_{stem}.parquet")
    # neighbour files
    near, _ = B.near_copy_matrix(df["text"].to_list())
    E = B.eligibility(df, near)
    tie = B.tie_hash(df)
    cos = (Q @ D.T).astype(np.float32)
    cand_lab = np.array([own.get(i, p) for i, p in zip(ids, pred)])
    q_gate = cand_lab  # own label if any else prediction
    has_own = np.array([i in own for i in ids])
    write_nbrs(f"M_cls_{stem}", gate_matrix(cos, E, pred, cand_lab), ids, tie, {"abstain": maxp})
    write_nbrs(f"M_gate_{stem}", gate_matrix(cos, E, q_gate, cand_lab), ids, tie, {"abstain": np.where(has_own, 1.0, maxp)})
    out["n_queries_own_label"] = int(has_own.sum())
    C.RES_DIR.mkdir(parents=True, exist_ok=True)
    (C.RES_DIR / f"m_cls_{stem}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def fsol_all() -> dict:
    df, D, Q = load_emb()
    ids = df["id"].to_list()
    near, _ = B.near_copy_matrix(df["text"].to_list())
    E = B.eligibility(df, near)
    tie = B.tie_hash(df)
    ssol, has = solution_cosine(df)
    S = f_sol_matrix((Q @ D.T).astype(np.float32), ssol, has, E, tie, np.arange(len(ids)))
    write_nbrs("F_sol", S, ids, tie)
    return {"items_with_block": int(has.sum()), "rows": len(ids)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    arg = sys.argv[2:] or []
    print(json.dumps({"cls": cls_all, "fsol": fsol_all}[sys.argv[1]](*arg), indent=1, ensure_ascii=False)[:3000])
