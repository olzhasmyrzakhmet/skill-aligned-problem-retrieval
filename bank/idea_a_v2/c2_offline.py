"""C2 and C3, estimated from labels already paid for. No paid call. Development only.

python -m bank.idea_a_v2.c2_offline     results/idea_a_v2/c2_offline.json

C2: a local score keeps k of the 20 candidates, so Haiku reads fewer. Assumes Haiku's verdicts would not change with fewer neighbours, so retained shares are upper bounds.
C3: no LLM at all: the score alone picks the list, with one global cut that shows as many items as the baseline. The cut is fitted on these same queries, so this is optimistic.
"""
import json
import sys
import zipfile

import numpy as np

from bank import idea_a as I
from bank import idea_a_bank as B
from bank import idea_a_eval as E
from bank import idea_a_h1_confirm as H
from bank.fetch import BANK
from bank.idea_a_v2.c1 import KRW, rows_of, shown
from pilot import config as C

SET = "eval19_v2_dev"
BASE = BANK / "idea_a_v2" / "m6" / "z"
REPEAT = BANK / "idea_a_v2" / "c1" / "repeat"
MODEL = C.ROOT / "data" / "kaggle" / "idea_a_lora_out" / "out" / "B"
REPORT = C.ROOT / "results" / "idea_a_v2" / "c2_offline.json"
USD_THINKING = 0.001453
KEEP = (5, 8, 10, 12, 15)


def retained(base: dict[str, list[dict]], score: dict[tuple[str, str], float], k: int, fam: dict[str, str]) -> dict:
    """How much of the baseline's list survives if Haiku reads only the top k by this score."""
    kept = total = with_list = same = 0
    for q, rows in base.items():
        s = shown(rows, fam)
        top = sorted(rows, key=lambda r: -score[(q, r["cid"])])[:k]
        t = shown(top, fam)
        kept += len(set(s) & set(t))
        total += len(s)
        with_list += bool(t)
        same += set(s) == set(t)
    return {"k": k, "baseline_shown_retained": round(kept / max(1, total), 4), "identical_queries": same, "queries_with_list": with_list}


def no_llm(base: dict[str, list[dict]], score: dict[tuple[str, str], float], fam: dict[str, str]) -> dict:
    target = sum(len(shown(r, fam)) for r in base.values())
    vals = sorted((score[(q, r["cid"])] for q, rows in base.items() for r in rows), reverse=True)
    low, high = 0, len(vals) - 1
    lists: dict[str, list[str]] = {}
    while low <= high:  # the cut whose family-filtered lists come closest to the baseline's count
        mid = (low + high) // 2
        cut = vals[mid]
        lists = {q: E.first_per_family([r["cid"] for r in sorted(rows, key=lambda r: -score[(q, r["cid"])]) if score[(q, r["cid"])] >= cut], fam)[:5] for q, rows in base.items()}
        if sum(map(len, lists.values())) < target:
            low = mid + 1
        else:
            high = mid - 1
    jac, hit, n = [], 0, 0
    label = {(q, r["cid"]): r["verdict"] for q, rows in base.items() for r in rows}
    yes = 0
    for q, rows in base.items():
        s, t = set(shown(rows, fam)), set(lists[q])
        jac.append(len(s & t) / len(s | t) if s | t else 1.0)
        hit += len(s & t)
        n += len(t)
        yes += sum(label[(q, c)] in {"exact", "ok"} for c in t)
    return {"shown": n, "shown_jaccard": round(float(np.mean(jac)), 4), "shown_kept_by_baseline_share": round(hit / max(1, n), 4), "share_baseline_says_yes": round(yes / max(1, n), 4), "queries_with_list": sum(bool(v) for v in lists.values())}


def main() -> None:
    qs = json.loads((BANK / SET / "queries.json").read_text(encoding="utf-8"))
    pool = {q: c for q, c in B.pool_dict().items() if q in set(qs)}
    n_of = {q: len(pool[q]) for q in pool}
    fam = E.families()
    H.OUT = BASE
    got, _ = H.run(None, {}, n_of, "rerank", B.BATCH_PRICE, 0.0)
    base = rows_of(got, pool)
    z = {(q, r["cid"]): -r["z_rank"] for q, rows in base.items() for r in rows}
    d = json.loads(zipfile.ZipFile(C.ROOT / "data" / "colab" / "e4_out" / "e4_out.zip").read("scores.json"))
    e4 = dict(zip((tuple(p) for p in d["pairs"]), d["trained"]))
    ids = {i: k for k, i in enumerate((MODEL / "ids.txt").read_text(encoding="utf-8").split("\n"))}
    D = np.load(MODEL / "L2.npy", mmap_mode="r")
    v = np.load(BANK / "idea_a_v2" / "b_query_vectors.npz", allow_pickle=False)
    Q = {str(i): x for i, x in zip(v["ids"], v["v"])}
    b = {k: float(Q[k[0]] @ np.asarray(D[ids[k[1]]])) for k in z}
    missing = sum(k not in e4 for k in z)
    rep = {"kind": "Estimates from existing labels, development only; verdicts may change with fewer neighbours, and the no-LLM cut is fitted on the same queries.", "queries": len(base), "krw_per_usd_assumed": KRW, "e4_pairs_missing": missing}
    scores = {"search_rank": z, "model_b": b}
    if not missing:
        scores["verifier_e4"] = e4
    rep["keep_k"] = {name: [retained(base, s, k, fam) for k in KEEP] for name, s in scores.items()}
    rep["no_llm"] = {name: no_llm(base, s, fam) for name, s in scores.items()}
    rep["cost_at_k_krw_rough"] = {k: round(USD_THINKING * (0.25 * (0.4 + 0.6 * k / 20) + 0.75 * k / 20) * KRW, 2) for k in KEEP}
    rep["cost_note"] = "Rough: input is 25% of cost with about 60% scaling with candidates, output 75% and proportional. Assumed shares; thinking may not scale linearly."
    fams = [fam.get(q, q) for q in json.loads(json.dumps(sorted(B.pool_dict())))]
    rep["bank_queries"] = len(fams)
    rep["bank_query_families"] = len(set(fams))
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
