"""C2: Haiku really reads 10 candidates instead of 20. Development only, cap CAP_USD.

python -m bank.idea_a_v2.c2_real --yes     data/bank/idea_a_v2/c2/, results/idea_a_v2/c2_real.json

Arms: top 10 by search rank; top 10 by mean rank of search and model B. Candidates stay in search order, as in the baseline. Same prompt, thinking and effort as the baseline.
Gates, written before any result. An arm passes only if all hold:
  kept: share of the baseline's shown items kept is at least the repeat run's minus 7 points (84.6 - 7 = 77.6%).
  lists: queries with a list at least 75 of those compared.
  cost: Haiku at most 1.4 KRW per query at the batch price with retries, at 1,400 KRW per dollar.
Passing means worth a closed test. It does not show accuracy or replace the baseline.
"""
import json
import sys

import numpy as np

from bank import idea_a as I
from bank import idea_a_bank as B
from bank import idea_a_eval as E
from bank import idea_a_h1_confirm as H
from bank.fetch import BANK
from bank.idea_a_v2.c1 import KRW, rows_of, shown
from pilot import config as C

SET = "eval19_v2_dev"
OUT = BANK / "idea_a_v2" / "c2"
MODEL = C.ROOT / "data" / "kaggle" / "idea_a_lora_out" / "out" / "B"
REPORT = C.ROOT / "results" / "idea_a_v2" / "c2_real.json"
CAP_USD = 0.40
K = 10
GATE_KEPT, GATE_LISTS, GATE_KRW = 0.776, 75, 1.4


def top_k(cands: list[str], scores: list[float], k: int) -> list[str]:
    """The k best by score, returned in the original order."""
    keep = set(sorted(range(len(cands)), key=lambda i: -scores[i])[:k])
    return [c for i, c in enumerate(cands) if i in keep]


def mean_rank(cands: list[str], b: dict[str, float]) -> list[float]:
    order_b = sorted(cands, key=lambda c: b[c])
    n = max(1, len(cands) - 1)
    return [((len(cands) - 1 - i) / n + order_b.index(c) / n) / 2 for i, c in enumerate(cands)]


def compare(base: dict, arm: dict, fam: dict) -> dict:
    qs = [q for q in base if q in arm]
    kept = total = lists = base_lists = same = agree = pairs = 0
    for q in qs:
        s, t = set(shown(base[q], fam)), set(shown(arm[q], fam))
        kept += len(s & t)
        total += len(s)
        lists += bool(t)
        base_lists += bool(s)
        same += s == t
        x = {r["cid"]: r["verdict"] for r in base[q]}
        for r in arm[q]:
            pairs += 1
            agree += (x[r["cid"]] == "exact") == (r["verdict"] == "exact")
    return {"queries": len(qs), "kept": kept, "total": total, "kept_share": round(kept / max(1, total), 4), "queries_with_list": lists, "baseline_with_list": base_lists, "identical_lists": same, "pair_exact_agreement": round(agree / max(1, pairs), 4)}


def main() -> None:
    if "--yes" not in sys.argv:
        sys.exit("refusing without --yes: announce the cap in COORDINATION.md first")
    qs = json.loads((BANK / SET / "queries.json").read_text(encoding="utf-8"))
    pool = {q: c for q, c in B.pool_dict().items() if q in set(qs)}
    ctx, cl, fam = I.load_ctx(), I.client(), E.families()
    H.CAP_USD = CAP_USD
    H.OUT = BANK / "idea_a_v2" / "m6" / "z"
    got, _ = H.run(cl, {}, {q: len(pool[q]) for q in pool}, "rerank", B.BATCH_PRICE, 0.0)
    base = rows_of(got, pool)
    ids = {i: k for k, i in enumerate((MODEL / "ids.txt").read_text(encoding="utf-8").split("\n"))}
    D = np.load(MODEL / "L2.npy", mmap_mode="r")
    v = np.load(BANK / "idea_a_v2" / "b_query_vectors.npz", allow_pickle=False)
    Q = {str(i): x for i, x in zip(v["ids"], v["v"])}
    arms = {"search": {q: pool[q][:K] for q in pool},
            "search_b": {q: top_k(pool[q], mean_rank(pool[q], {c: float(Q[q] @ np.asarray(D[ids[c]])) for c in pool[q]}), K) for q in pool}}
    rep = {"kind": "Development only. Agreement with a working baseline, not accuracy.", "gates": {"kept": GATE_KEPT, "lists": GATE_LISTS, "krw": GATE_KRW}, "krw_per_usd_assumed": KRW, "arms": {}}
    spent = 0.0
    for name, p in arms.items():
        H.OUT = OUT / name
        H.OUT.mkdir(parents=True, exist_ok=True)
        got, spent = H.run(cl, {q: B.params(B.prompt_for(ctx, q, p[q])) for q in p}, {q: len(p[q]) for q in p}, "rerank", B.BATCH_PRICE, spent)
        rows = {q: [{"qid": q, "cid": c, "z_rank": pool[q].index(c) + 1, **got[q]["rows"][k]} for k, c in enumerate(p[q], 1)] for q in got}
        total = sum(json.loads(x).get("usd", 0.0) for x in (H.OUT / "rerank_raw.jsonl").read_text(encoding="utf-8").splitlines())
        krw = round(total / max(1, len(got)) * KRW, 2)
        c = compare(base, rows, fam)
        rep["arms"][name] = {**c, "haiku_krw": krw, "unparsed": len(p) - len(got), "passes": bool(c["kept_share"] >= GATE_KEPT and c["queries_with_list"] >= GATE_LISTS and krw <= GATE_KRW)}
    rep["usd_this_run"] = round(spent, 3)
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
