"""Hybrid baseline (C_co24) against R20 and Z_txt on the whole bank (deviation 93).

python -m bank.hybrid_compare run        every stage in order, resumable (a stage whose output exists is skipped)
python -m bank.hybrid_compare <stage>    queries | emb | cand | rr | rank | judge | report

C_co24 = exactly pilot/baselines.c_co24_pre + Qwen3-Reranker-0.6B (pilot deviation 36), on the bank:
  Z_txt06 (Qwen3-Embedding-0.6B, Kaggle) cosine and TF-IDF char_wb(2,4) cosine (fit on all bank OCR texts), each ranked over the
  whole eligible pool, RRF(k=60), top-24, then the reranker probability. Eligibility = bank/neighbours.py (other sib_cluster, other
  dup_group, char-5-gram Jaccard < 0.90) plus usable text (>= 20 chars) for query and candidate. Only the 40 fresh queries are run.

Everything goes to data/bank/eval3 (queries, intermediate files, rankings, judgments). Anthropic spend is logged in
data/bank/eval3/usage.jsonl and capped at CAP_USD for this task. OpenRouter is never used.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from bank import eval as ev
from bank import kjob_bank as kb
from bank import neighbours as nb
from bank.fetch import BANK
from pilot import baselines as pb
from pilot import config as C
from pilot import kjob as K

EVAL3 = BANK / "eval3"
PREFIX = "bank-eval3"
N_QUERIES = 40
CAP_USD = 5.5  # task budget is $6; judging stops itself at this projected total
GPU_CAP_H = 1.0
RES = C.RES_DIR
HOLDS_DELTA = ev.HOLDS_DELTA
MIN_CHARS = ev.MIN_CHARS
TOP = pb.CO24_TOP
SYS = ("C_co24", "R20", "Z_txt")
EMB_JOB, RR_JOB = "bankco06", "bankco24"
WAIT_S, WAIT_MAX_S = 45, 3 * 3600


def configure() -> None:
    """Point bank/eval.py's judging and spend accounting at this task's folder and cap (as bank/improve.py does for its own)."""
    ev.EVAL = EVAL3
    ev.USAGE = EVAL3 / "usage.jsonl"
    ev.CAP_USD = CAP_USD
    # bank/eval.py's start-up per-request guesses (A 0.012, B 0.025) are 5x the measured means (A 0.0023, B 0.0054 over 959 replies in
    # data/bank/eval and eval2); the guard would stop a $3 run at the $5.5 cap. Use the measured means plus ~20% until 5 real records exist.
    ev.EST_USD.update({"A": 0.003, "B": 0.0065, "C": 0.0065})


# ----------------------------------------------------------------------------- pure parts
def pick_queries(sem_of: dict[str, str], usable: set[str], old: set[str], n: int = N_QUERIES) -> list[str]:
    """bank/eval.choose_queries with prefix bank-eval3 over the usable items that no earlier evaluation set used."""
    return ev.choose_queries(sem_of, usable - old, n, PREFIX)


def tfidf_matrix(texts: list[str]):
    """The hybrid baseline's lexical ranker as in pilot/baselines.c_co24_pre: char_wb (2,4) n-grams, defaults otherwise, fit on all texts."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit_transform(texts)


def eligible_row(row: int, X_ng, n_gram: np.ndarray, sib: np.ndarray, dup: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Bool [N]: bank/neighbours eligibility of every candidate for query `row`, restricted to usable candidates."""
    e = nb.eligible_block(slice(row, row + 1), X_ng, n_gram, sib, dup)[0]
    return e & usable


def co24_candidates(z_row: np.ndarray, tf_row: np.ndarray, el: np.ndarray, tie: np.ndarray, k: int = TOP) -> list[int]:
    """Top-k global indices by RRF(60) of the embedding rank and the TF-IDF rank, both over the eligible set `el` (index array);
    ties by the fixed hash. z_row / tf_row are the scores of the candidates `el`, in the same order."""
    S = np.full(len(tie), -np.inf, np.float32)
    S[el] = pb.rrf_fuse([pb.rank_in(z_row, tie[el]), pb.rank_in(tf_row, tie[el])])
    return [int(i) for i in pb.top_idx(S, tie, k)]


def rerank_order(cids: list[str], probs: list[float]) -> list[str]:
    """Pre-rerank order -> order by reranker probability, ties by pre-rank (pilot.baselines.build_co24_final)."""
    p = np.asarray(probs, np.float64)
    return [cids[int(i)] for i in np.lexsort((np.arange(len(cids)), -p))]


def rule_holds(delta: float, ci_lo: float) -> bool:
    return bool(delta >= HOLDS_DELTA and ci_lo > 0)


def wins(a: dict[str, float], b: dict[str, float]) -> dict:
    """Per-query comparison of two score dicts on the same keys."""
    d = [round(a[q] - b[q], 9) for q in a]
    return {"wins": sum(x > 0 for x in d), "ties": sum(x == 0 for x in d), "losses": sum(x < 0 for x in d), "n": len(d)}


def pool_sizes(pairs: list[tuple[str, str, str]]) -> dict:
    per: dict[str, int] = {}
    for _, q, _ in pairs:
        per[q] = per.get(q, 0) + 1
    v = list(per.values())
    return {"pairs": len(pairs), "mean": float(np.mean(v)), "min": min(v), "max": max(v), "median": float(np.median(v))}


def candidate_hit(analogs: dict[str, set[str]], cand: dict[str, list[str]]) -> dict:
    """Share of judged analogs that are inside each query's candidate set (pooled and per-query mean)."""
    tot = hit = 0
    per = []
    for q, a in analogs.items():
        if not a:
            continue
        h = len(a & set(cand.get(q, [])))
        tot += len(a)
        hit += h
        per.append(h / len(a))
    return {"analogs": tot, "in_set": hit, "pooled": hit / tot if tot else None,
            "per_query_mean": float(np.mean(per)) if per else None, "queries": len(per)}


# ----------------------------------------------------------------------------- data
def bank_frame() -> pl.DataFrame:
    """Bank items in items.parquet order with OCR text ('' where missing), as kjob_bank.prepare_bankemb."""
    items = pl.read_parquet(BANK / "items.parquet").select("id", "sib_cluster", "dup_group", "majorUnit")
    ocr = pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text")
    return items.join(ocr, on="id", how="left").with_columns(pl.col("text").fill_null(""))


def earlier_sets() -> set[str]:
    old = set(json.loads((BANK / "eval" / "queries.json").read_text(encoding="utf-8"))["queries"])
    q2 = json.loads((BANK / "eval2" / "queries.json").read_text(encoding="utf-8"))
    return old | set(q2["fresh"]) | set(q2["extra"])


# ----------------------------------------------------------------------------- stages
def stage_queries() -> None:
    EVAL3.mkdir(parents=True, exist_ok=True)
    f = EVAL3 / "queries.json"
    if f.exists():
        return
    d = ev.load_all()
    rq = set(d["rr"]["qid"].unique().to_list())
    usable = {i for i in rq if len(d["text"].get(i) or "") >= MIN_CHARS and (BANK / "crops" / f"{i}.webp").exists()}
    old = earlier_sets()
    qs = pick_queries(d["sem"], usable, old)
    per = {s: sum(d["sem"][q] == s for q in qs) for s in ev.SEMESTERS}
    f.write_text(json.dumps({
        "rule": "deviation 93: bank/eval.choose_queries, prefix bank-eval3, even across the six semesters; excludes the 40 of data/bank/eval "
                "and every query of data/bank/eval2/queries.json (the 40 fresh and the 160 extra); ocr >= 20 chars, crop present, present in "
                "rerank.parquet. Saved before any system output or judgment.",
        "per_semester": per, "n_excluded": len(old), "overlap_with_earlier": sorted(set(qs) & old), "queries": qs}, indent=1, ensure_ascii=False),
        encoding="utf-8")
    print("queries", len(qs), per, flush=True)


def load_queries() -> list[str]:
    return json.loads((EVAL3 / "queries.json").read_text(encoding="utf-8"))["queries"]


# ---- Kaggle plumbing (kjob_bank conventions: private dataset + private kernel, ledger in results/gpu_ledger.jsonl)
def prepare_emb(indir: Path) -> None:
    df = bank_frame()
    (indir / "job.json").write_text(json.dumps({
        "mode": "embed", "systems": ["Z_txt06"], "ids": df["id"].to_list(), "texts": df["text"].to_list(), "crops": [],
        "instruction": kb.INSTRUCTION}), encoding="utf-8")
    print(f"prepared {EMB_JOB}: {df.height} texts", flush=True)


def prepare_rr(indir: Path) -> None:
    pairs = pl.read_parquet(EVAL3 / "rerank_pairs.parquet")
    ocr = pl.read_parquet(BANK / "ocr_prob.parquet")
    need = set(pairs["qid"]) | set(pairs["cid"])
    texts = {i: t for i, t in ocr.select("id", "text").iter_rows() if i in need}
    (indir / "job.json").write_text(json.dumps({
        "mode": "rerank", "pairs": pairs.select("qid", "cid").rows(), "texts": texts, "instruction": K.RERANK_TASK}), encoding="utf-8")
    print(f"prepared {RR_JOB}: {pairs.height} pairs", flush=True)


kb.PREPARE[EMB_JOB] = prepare_emb
kb.PREPARE[RR_JOB] = prepare_rr


def gpu_spent_h() -> float:
    return kb.spent_h(EMB_JOB) + kb.spent_h(RR_JOB)


def wait_kernel(job: str) -> None:
    t0 = time.time()
    while True:
        out = K.status(job)
        if "COMPLETE" in out:
            return
        if any(w in out for w in ("ERROR", "CANCEL", "FAILED")):
            raise SystemExit(f"kernel {job} ended badly: {out}")
        if time.time() - t0 > WAIT_MAX_S:
            raise SystemExit(f"kernel {job} not finished after {WAIT_MAX_S} s: {out}")
        time.sleep(WAIT_S)


def pull_kernel(job: str) -> Path:
    """kernels output -> data/kaggle/<job>_out; one ledger line (job name = kernel job); returns the folder with run.json."""
    out = K.DATA / f"{job}_out"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    r = K.kaggle("kernels", "output", f"{K.USER}/spr-{job}", "-p", str(out))
    print(r.stdout[-400:], r.stderr[-400:], flush=True)
    run = next(out.rglob("run.json"), None)
    if run is None:
        raise SystemExit("no run.json in kernel output (not finished or failed)")
    rj = json.loads(run.read_text(encoding="utf-8"))
    with K.LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"host": "kaggle-T4", "job": job, "wall_h": round(rj["wall_total_s"] / 3600, 3),
                            "ts": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    print("pulled", job, "wall_s", rj["wall_total_s"], "gpu_h_total", round(gpu_spent_h(), 3), json.dumps(rj.get("info"))[:400], flush=True)
    return run.parent


def run_kernel(job: str) -> Path:
    if gpu_spent_h() > GPU_CAP_H - 0.05:
        raise SystemExit(f"GPU cap {GPU_CAP_H} h reached: {gpu_spent_h():.3f} h")
    kb.push(job)
    time.sleep(20)
    wait_kernel(job)
    return pull_kernel(job)


EMB06 = EVAL3 / "emb06"


def stage_emb() -> None:
    if (EMB06 / "Z_txt06.q.npy").exists():
        return
    d = run_kernel(EMB_JOB)
    EMB06.mkdir(parents=True, exist_ok=True)
    for f in ("Z_txt06.npy", "Z_txt06.q.npy", "ids.txt"):
        shutil.copy2(d / f, EMB06 / f)
    ids = (EMB06 / "ids.txt").read_text(encoding="utf-8").split("\n")
    assert ids == bank_frame()["id"].to_list(), "kernel row order differs from items.parquet"
    assert ids == (BANK / "emb" / "ids.txt").read_text(encoding="utf-8").split("\n"), "differs from emb/ids.txt (Z_txt rows)"
    D, Q = np.load(EMB06 / "Z_txt06.npy"), np.load(EMB06 / "Z_txt06.q.npy")
    assert D.shape == Q.shape == (len(ids), 1024) and not np.isnan(D).any() and not np.isnan(Q).any(), (D.shape, Q.shape)
    assert abs(float(np.linalg.norm(D[0])) - 1) < 1e-2


def stage_cand() -> None:
    """C_co24 pre-rerank top-24 for the 40 queries -> nbrs_C_co24_pre.parquet, rerank_pairs.parquet."""
    if (EVAL3 / "rerank_pairs.parquet").exists():
        return
    df = bank_frame()
    ids = df["id"].to_list()
    row = {i: k for k, i in enumerate(ids)}
    D, Q = np.load(EMB06 / "Z_txt06.npy"), np.load(EMB06 / "Z_txt06.q.npy")
    texts = df["text"].to_list()
    usable = np.array([len(t) >= MIN_CHARS for t in texts])
    X_ng = nb.ngram_matrix(texts)
    n_gram = np.asarray(X_ng.sum(1)).ravel()
    sib, dup = df["sib_cluster"].to_numpy(), df["dup_group"].to_numpy()
    tie = pb.tie_hash(df)
    X_tf = tfidf_matrix(texts)
    rows = []
    for q in load_queries():
        r = row[q]
        el = np.flatnonzero(eligible_row(r, X_ng, n_gram, sib, dup, usable))
        z = (Q[r] @ D[el].T).astype(np.float32)
        tf = (X_tf[r] @ X_tf[el].T).toarray().ravel()
        for rank, c in enumerate(co24_candidates(z, tf, el, tie), 1):
            rows.append((q, rank, ids[c]))
        print("cand", q, len(el), flush=True)
    pre = pl.DataFrame(rows, schema={"qid": pl.String, "rank": pl.Int32, "cid": pl.String}, orient="row")
    assert pre.group_by("qid").len()["len"].min() == TOP and pre.height == TOP * N_QUERIES
    pre.write_parquet(EVAL3 / "nbrs_C_co24_pre.parquet")
    pre.select("qid", "cid").write_parquet(EVAL3 / "rerank_pairs.parquet")


def stage_rr() -> None:
    if (EVAL3 / "rerank_scores.json").exists():
        return
    d = run_kernel(RR_JOB)
    sc = json.loads((d / "rerank.json").read_text(encoding="utf-8"))
    pairs = pl.read_parquet(EVAL3 / "rerank_pairs.parquet").rows()
    assert len(sc) == len(pairs) == len({f"{q}|{c}" for q, c in pairs}) and all(f"{q}|{c}" in sc for q, c in pairs)
    assert not any(np.isnan(v) for v in sc.values())
    (EVAL3 / "rerank_scores.json").write_text(json.dumps(sc), encoding="utf-8")


def stage_rank() -> dict[str, dict[str, list[str]]]:
    """Rankings of the three systems for the 40 queries -> rankings.json (top-5 each) and nbrs_C_co24.parquet (top-24, reranked)."""
    d = ev.load_all()
    qs = load_queries()
    base = ev.system_lists(d["rr"], qs)
    pre = pl.read_parquet(EVAL3 / "nbrs_C_co24_pre.parquet")
    sc = json.loads((EVAL3 / "rerank_scores.json").read_text(encoding="utf-8"))
    full, rows = {}, []
    for (q,), g in pre.group_by("qid", maintain_order=True):
        g = g.sort("rank")
        cids = g["cid"].to_list()
        probs = [sc[f"{q}|{c}"] for c in cids]
        full[q] = rerank_order(cids, probs)
        rows += [(q, i + 1, c, sc[f"{q}|{c}"]) for i, c in enumerate(full[q])]
    pl.DataFrame(rows, schema={"qid": pl.String, "rank": pl.Int32, "cid": pl.String, "score": pl.Float64},
                 orient="row").write_parquet(EVAL3 / "nbrs_C_co24.parquet")
    lists = {"C_co24": {q: full[q][:5] for q in qs}, "R20": base["R20"], "Z_txt": base["Z_txt"]}
    assert all(len(v) == len(qs) for v in lists.values())
    (EVAL3 / "rankings.json").write_text(json.dumps(lists, ensure_ascii=False), encoding="utf-8")
    return lists


def load_lists() -> dict[str, dict[str, list[str]]]:
    return json.loads((EVAL3 / "rankings.json").read_text(encoding="utf-8"))


def stage_judge() -> None:
    configure()
    d = ev.load_all()
    lists = load_lists()
    pairs = ev.pairs_of(lists)
    for _, q, c in pairs:
        assert (BANK / "crops" / f"{q}.webp").exists() and (BANK / "crops" / f"{c}.webp").exists(), (q, c)
    print("queries", len(lists["R20"]), "pairs", len(pairs), pool_sizes(pairs), flush=True)
    ev.judge_pairs(ev.client(), pairs, "co", d["text"])


def stage_report() -> dict:
    configure()
    d = ev.load_all()
    qs = load_queries()
    lists = load_lists()
    pairs = ev.pairs_of(lists)
    j = ev.judgment_frame(["co"], pairs)
    assert j.height == len(pairs), "unjudged pairs left"
    geo = [q for q in qs if d["sem"][q] in ev.GEOMETRY]
    oth = [q for q in qs if d["sem"][q] not in ev.GEOMETRY]
    out: dict = {"deviation": 93, "n_queries": len(qs), "per_semester": json.loads((EVAL3 / "queries.json").read_text(encoding="utf-8"))["per_semester"]}
    main = ev.summarise(j, lists, qs, star="R20", base="C_co24")
    zc = ev.summarise(j, lists, qs, star="Z_txt", base="C_co24")
    out["systems"] = main["systems"]
    out["R20_minus_C_co24"] = {"primary": main["delta_vs"]["C_co24"]["primary"], "templates_counted": main["delta_vs"]["C_co24"]["with_iso"]}
    out["R20_minus_Z_txt"] = {"primary": main["delta_vs"]["Z_txt"]["primary"], "templates_counted": main["delta_vs"]["Z_txt"]["with_iso"]}
    out["Z_txt_minus_C_co24"] = {"primary": zc["delta_vs"]["C_co24"]["primary"], "templates_counted": zc["delta_vs"]["C_co24"]["with_iso"]}
    dl = out["R20_minus_C_co24"]["primary"]
    out["holds"] = rule_holds(dl["delta"], dl["ci_lo"])
    out["rule"] = (f"HOLDS only if R20 - C_co24 primary nDCG@5 >= {HOLDS_DELTA} with CI lower bound > 0 over all {len(qs)} queries (deviation 93)")
    for name, sub in (("geometry_heavy", geo), ("others", oth)):
        a = ev.summarise(j, lists, sub, "R20", "C_co24")
        b = ev.summarise(j, lists, sub, "Z_txt", "C_co24")
        out[name] = {"n_queries": len(sub), "systems": a["systems"],
                     "R20_minus_C_co24": {"primary": a["delta_vs"]["C_co24"]["primary"], "templates_counted": a["delta_vs"]["C_co24"]["with_iso"]},
                     "Z_txt_minus_C_co24": {"primary": b["delta_vs"]["C_co24"]["primary"], "templates_counted": b["delta_vs"]["C_co24"]["with_iso"]}}
    _, pq = ev.evaluate(j, lists, qs, star="R20")
    per, wl = {}, {}
    for v in ("primary", "with_iso"):
        nd = {s: dict(pq.filter(pl.col("system") == s).select("qid", f"ndcg_{v}").iter_rows()) for s in SYS}
        wl[v] = {"R20_vs_C_co24": wins(nd["R20"], nd["C_co24"]), "Z_txt_vs_C_co24": wins(nd["Z_txt"], nd["C_co24"]),
                 "R20_vs_Z_txt": wins(nd["R20"], nd["Z_txt"])}
        per[v] = {q: {s: round(nd[s][q], 4) for s in SYS} for q in qs}
    out["per_query_wins"] = wl
    out["per_query_ndcg"] = per
    # candidate hit of judged analogs (judged final >= 2), relative to the judged pool (top-5 of the three systems)
    final = {(q, c): f for q, c, f in j.select("qid", "cid", "final").iter_rows()}
    flagged = {(q, c) for q, c, i, cp in j.select("qid", "cid", "isomorph", "copy").iter_rows() if i or cp}
    pre = pl.read_parquet(EVAL3 / "nbrs_C_co24_pre.parquet").sort("qid", "rank")
    co_set = {q: g["cid"].to_list() for (q,), g in pre.group_by("qid")}
    zt = {q: g.sort("z_rank")["cid"].to_list() for (q,), g in d["rr"].filter(pl.col("qid").is_in(qs)).group_by("qid")}
    nz = pl.read_parquet(BANK / "nbrs_Z_txt.parquet").filter(pl.col("qid").is_in(qs)).sort("qid", "rank")
    z24 = {q: g["cid"].to_list()[:TOP] for (q,), g in nz.group_by("qid")}
    for name, keep in (("judged_analogs_final_ge2", lambda k: final[k] >= 2), ("judged_analogs_final_ge2_not_flagged", lambda k: final[k] >= 2 and k not in flagged)):
        an = {q: {c for (qq, c) in final if qq == q and keep((qq, c))} for q in qs}
        out[name] = {"C_co24_top24_candidates": candidate_hit(an, co_set), "Z_txt_top20_candidates_R20": candidate_hit(an, {q: v[:20] for q, v in zt.items()}),
                     "Z_txt_top24_candidates": candidate_hit(an, z24),
                     "C_co24_top24_geometry_heavy": candidate_hit({q: an[q] for q in geo}, co_set),
                     "C_co24_top24_others": candidate_hit({q: an[q] for q in oth}, co_set),
                     "Z_txt_top20_geometry_heavy": candidate_hit({q: an[q] for q in geo}, {q: v[:20] for q, v in zt.items()}),
                     "Z_txt_top20_others": candidate_hit({q: an[q] for q in oth}, {q: v[:20] for q, v in zt.items()})}
    out["candidate_hit_note"] = ("judged analogs exist only inside the pool = union of the top-5 of the three systems, so an analog that no system put "
                                 "in its top-5 is invisible; the shares are relative to that pool, not to the whole bank")
    out["pool_size_per_query"] = pool_sizes(pairs)
    sets = {s: {(q, c) for q, ls in lists[s].items() for c in ls} for s in SYS}
    out["pool_overlap_pairs"] = {"C_co24&R20": len(sets["C_co24"] & sets["R20"]), "C_co24&Z_txt": len(sets["C_co24"] & sets["Z_txt"]),
                                 "R20&Z_txt": len(sets["R20"] & sets["Z_txt"]), "union": len(set().union(*sets.values())), "per_system": 5 * len(qs)}
    out["flagged_in_top5"] = {s: sum(p in flagged for p in sets[s]) for s in SYS}
    a, b = j["a"].to_numpy(), j["b"].to_numpy()
    out["judging"] = {"pairs": j.height, "third_pass": int((abs(a - b) >= 2).sum()), "flagged_pairs": len(flagged),
                      "exact_agreement_AB": float((a == b).mean()), "mean_abs_gap": float(abs(a - b).mean()),
                      "usd_anthropic": round(ev.spent_usd(), 3), "openrouter_used": False}
    out["gpu"] = {"t4_hours": round(gpu_spent_h(), 3), "cap_h": GPU_CAP_H}
    out["limits"] = ("A generic hybrid baseline, not any production system; LLM judges (Claude family) with a Claude-family "
                     "reranker (R20); no teacher validation; 40 queries; pool = top-5 union so analogs outside it are unseen.")
    j.write_parquet(EVAL3 / "judgments.parquet")
    (RES / "bank_hybrid_compare.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("holds", "R20_minus_C_co24", "Z_txt_minus_C_co24", "per_query_wins", "pool_size_per_query", "judging", "gpu")},
                     ensure_ascii=False, indent=1), flush=True)
    return out


STAGES = {"queries": stage_queries, "emb": stage_emb, "cand": stage_cand, "rr": stage_rr, "rank": stage_rank, "judge": stage_judge, "report": stage_report}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", *STAGES])
    a = ap.parse_args()
    for s in (list(STAGES) if a.stage == "run" else [a.stage]):
        print(f"=== {s}", flush=True)
        STAGES[s]()


if __name__ == "__main__":
    sys.exit(main())
