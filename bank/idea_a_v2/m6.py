"""M6 of the master plan: where is the loss? On eval19_v2_dev only. eval19_v2_cal and eval19_v2_final stay unread.

python -m bank.idea_a_v2.m6 --yes     data/bank/idea_a_v2/m6/, results/idea_a_v2/m6_bottleneck.json, cap CAP_USD

Search pools: Z_txt top-20 and model B top-20, under the same filters. Labels: the Haiku scale v3 in the same format as before, so these are silver labels from a labeler that failed its check.
The numbers separate search from selection; they do not establish precision. Oracle means: positives inside the labeled union, so it is pooled, not true recall over the bank.
"""
import json
import sys

import numpy as np
import polars as pl

from bank import idea_a as I
from bank import idea_a_bank as B
from bank import idea_a_eval as E
from bank import idea_a_h1_confirm as H
from bank.fetch import BANK
from pilot import config as C

SET = "eval19_v2_dev"
OUT = BANK / "idea_a_v2" / "m6"
VECTORS = BANK / "idea_a_v2" / "b_query_vectors.npz"
MODEL_DIR = C.ROOT / "data" / "kaggle" / "idea_a_lora_out" / "out" / "B"
REPORT = C.ROOT / "results" / "idea_a_v2" / "m6_bottleneck.json"
CAP_USD = 0.6
YES = {"exact", "ok"}
SHOW = 5


def oracle_at_5(rows: list[dict], fam: dict[str, str]) -> tuple[int, int]:
    """(yes, exact) a perfect selector could show from these labeled candidates: at most five, one problem per family."""
    yes = {fam.get(r["cid"], r["cid"]) for r in rows if r["verdict"] in YES}
    exact = {fam.get(r["cid"], r["cid"]) for r in rows if r["verdict"] == "exact"}
    return min(SHOW, len(yes)), min(SHOW, len(exact))


def summarize(by_q: dict[str, list[dict]], qs: list[str], fam: dict[str, str]) -> dict:
    y, e = zip(*(oracle_at_5(by_q.get(q, []), fam) for q in qs))
    top5 = [r for q in qs for r in by_q.get(q, []) if r["z_rank"] <= 5]
    top20 = [r for q in qs for r in by_q.get(q, [])]
    share = lambda rows, want: round(sum(r["verdict"] in want for r in rows) / max(1, len(rows)), 4)
    return {"queries_labeled": sum(q in by_q for q in qs), "top5_yes_share": share(top5, YES), "top5_exact_share": share(top5, {"exact"}), "top20_yes_share": share(top20, YES),
            "oracle_yes_at_5": round(float(np.mean(y)), 3), "oracle_exact_at_5": round(float(np.mean(e)), 3), "queries_with_a_yes": round(float(np.mean([v > 0 for v in y])), 3),
            "queries_with_an_exact": round(float(np.mean([v > 0 for v in e])), 3), "queries_with_5_yes": round(float(np.mean([v >= 5 for v in y])), 3), "queries_with_3_exact": round(float(np.mean([v >= 3 for v in e])), 3)}


def label(name: str, pool: dict[str, list[str]], ctx: dict, cl, spent: float) -> tuple[dict[str, list[dict]], float]:
    H.OUT = OUT / name
    H.OUT.mkdir(parents=True, exist_ok=True)
    H.CAP_USD = CAP_USD
    got, spent = H.run(cl, {q: B.params(B.prompt_for(ctx, q, pool[q])) for q in pool}, {q: len(pool[q]) for q in pool}, "rerank", B.BATCH_PRICE, spent)
    return {q: [{"qid": q, "cid": c, "z_rank": k, **got[q]["rows"][k]} for k, c in enumerate(pool[q], 1)] for q in got}, spent


def pools(qs: list[str]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    OUT.mkdir(parents=True, exist_ok=True)
    z = {q: c for q, c in B.pool_dict().items() if q in set(qs)}
    path = OUT / "pool_b.parquet"
    if not path.exists():
        ids = (BANK / "emb" / "ids.txt").read_text(encoding="utf-8").split("\n")
        ids_l2 = (MODEL_DIR / "ids.txt").read_text(encoding="utf-8").split("\n")
        pos, idx = {i: k for k, i in enumerate(ids_l2)}, {i: k for k, i in enumerate(ids)}
        D = np.load(MODEL_DIR / "L2.npy")[[pos[i] for i in ids]]
        d = np.load(VECTORS, allow_pickle=False)
        vec = {str(i): v for i, v in zip(d["ids"], d["v"])}
        Q = np.zeros_like(D)
        for q in qs:
            Q[idx[q]] = vec[q]
        B.build_pool(D, Q, set(qs), path, OUT / "pool_b_deep.parquet")
    b: dict[str, list[str]] = {}
    for q, c in pl.read_parquet(path).sort(["qid", "z_rank"]).select("qid", "cid").iter_rows():
        b.setdefault(q, []).append(c)
    return z, b


def main() -> None:
    if "--yes" not in sys.argv:
        sys.exit("refusing without --yes: announce the cap in COORDINATION.md first")
    qs = json.loads((BANK / SET / "queries.json").read_text(encoding="utf-8"))
    z, b = pools(qs)
    lost = [q for q in qs if q not in z or q not in b]
    if lost:
        sys.exit(f"queries without a pool: {len(lost)}")
    ctx, cl = I.load_ctx(), I.client()
    fam = E.families()
    lz, spent = label("z", z, ctx, cl, 0.0)
    lb, spent = label("b", b, ctx, cl, spent)
    union = {q: {r["cid"]: r for r in lz.get(q, []) + lb.get(q, [])} for q in qs}
    # the same pair can get two verdicts, because it was judged beside other candidates; count how often, and take no as the cautious value
    both = disagree = 0
    for q in qs:
        a, c = {r["cid"]: r["verdict"] for r in lz.get(q, [])}, {r["cid"]: r["verdict"] for r in lb.get(q, [])}
        for k in set(a) & set(c):
            both += 1
            if (a[k] in YES) != (c[k] in YES):
                disagree += 1
                union[q][k] = {**union[q][k], "verdict": "no"}
    lu = {q: list(v.values()) for q, v in union.items()}
    z_set = {q: {r["cid"] for r in lz.get(q, [])} for q in qs}
    only_b = [r for q in qs for r in lb.get(q, []) if r["cid"] not in z_set[q]]
    rep = {"set": SET, "kind": "Silver labels from Haiku v3, which failed its check. Separates search from selection; not a precision result.", "usd_this_run": round(spent, 3),
           "z_txt": summarize(lz, qs, fam), "model_b": summarize(lb, qs, fam), "union": summarize(lu, qs, fam),
           "overlap_share_of_b_in_z": round(1 - len(only_b) / max(1, sum(len(v) for v in lb.values())), 3), "yes_share_of_b_only_candidates": round(sum(r["verdict"] in YES for r in only_b) / max(1, len(only_b)), 4),
           "pairs_seen_in_both_pools": both, "pairs_with_a_different_yes_no": disagree, "contract_coverage_75": "queries_with_a_yes", "contract_useful_2_5": "oracle_yes_at_5"}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
