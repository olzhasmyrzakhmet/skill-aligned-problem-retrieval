"""Cascade simulated on labels already paid for. No paid call. Development only.

python -m bank.idea_a_v2.c3_cascade_sim     results/idea_a_v2/c3_cascade_sim.json

A local score decides which candidates Haiku reads; one global cut, not a fixed count per query. The cut is chosen on one half of the queries and scored on the other, and the reverse.
Scored with the repeat run's labels, so Haiku's own noise is included, against the baseline's list. Verdicts might still change with fewer neighbours, which only a real run can show.
Queries whose family was in model B's training are reported separately.
"""
import json
import random
import sys
import zipfile

import numpy as np

from bank import idea_a as I  # noqa: F401
from bank import idea_a_bank as B
from bank import idea_a_eval as E
from bank import idea_a_h1_confirm as H
from bank.fetch import BANK
from bank.idea_a_v2.c1 import KRW, rows_of, shown
from pilot import config as C

SET = "eval19_v2_dev"
MODEL = C.ROOT / "data" / "kaggle" / "idea_a_lora_out" / "out" / "B"
REPORT = C.ROOT / "results" / "idea_a_v2" / "c3_cascade_sim.json"
USD_THINKING = 0.001453
READ = (5, 6, 8, 10, 12)
SPLITS = 20


def krw(n: float, fixed_output: float) -> float:
    """Haiku per query if it reads n of 20. Candidates are about 41% of input; output scales with n apart from fixed_output, which is an assumption."""
    return round(USD_THINKING * KRW * (0.25 * (0.59 + 0.41 * n / 20) + 0.75 * (fixed_output + (1 - fixed_output) * n / 20)), 2)


def apply(base: dict, other: dict, score: dict, cut: float, fam: dict, qs: list[str]) -> dict:
    kept = total = read = lists = base_lists = 0
    for q in qs:
        s = shown(base[q], fam)
        rows = [r for r in other[q] if score[(q, r["cid"])] >= cut]
        read += len(rows)
        t = shown(rows, fam)
        kept += len(set(s) & set(t))
        total += len(s)
        lists += bool(t)
        base_lists += bool(s)
    return {"kept": kept, "total": total, "read": read / max(1, len(qs)), "lists": lists, "base_lists": base_lists, "queries": len(qs)}


def cut_for(score: dict, qs: list[str], rows: dict, n: float) -> float:
    vals = sorted((score[(q, r["cid"])] for q in qs for r in rows[q]), reverse=True)
    return vals[min(len(vals) - 1, int(n * len(qs)))]


def crossfit(base: dict, other: dict, score: dict, n: int, fam: dict, qs: list[str], only: set[str] | None) -> dict:
    keep, read, lists, total, base_lists, count = 0, 0.0, 0, 0, 0, 0
    for seed in range(SPLITS):
        order = sorted(qs)
        random.Random(seed).shuffle(order)
        a, b = order[: len(order) // 2], order[len(order) // 2:]
        for fit, test in ((a, b), (b, a)):
            got = apply(base, other, score, cut_for(score, fit, base, n), fam, [q for q in test if only is None or q in only])
            keep += got["kept"]
            total += got["total"]
            read += got["read"] * got["queries"]
            lists += got["lists"]
            base_lists += got["base_lists"]
            count += got["queries"]
    return {"target_read": n, "mean_read": round(read / max(1, count), 2), "list_items_kept": round(keep / max(1, total), 4), "queries_with_list_share": round(lists / max(1, count), 3), "baseline_with_list_share": round(base_lists / max(1, count), 3),
            "haiku_krw_low": krw(read / max(1, count), 0.0), "haiku_krw_high": krw(read / max(1, count), 0.25)}


def rank_mean(pairs: list[tuple], *scores: dict) -> dict:
    """Mean of per-query percentile ranks, so scales do not matter."""
    by_q: dict[str, list[tuple]] = {}
    for k in pairs:
        by_q.setdefault(k[0], []).append(k)
    out: dict[tuple, float] = {k: 0.0 for k in pairs}
    for s in scores:
        for ks in by_q.values():
            for pos, k in enumerate(sorted(ks, key=lambda x: s[x])):
                out[k] += pos / max(1, len(ks) - 1) / len(scores)
    return out


def main() -> None:
    qs = json.loads((BANK / SET / "queries.json").read_text(encoding="utf-8"))
    pool = {q: c for q, c in B.pool_dict().items() if q in set(qs)}
    n_of = {q: len(pool[q]) for q in pool}
    fam = E.families()
    H.OUT = BANK / "idea_a_v2" / "m6" / "z"
    got, _ = H.run(None, {}, n_of, "rerank", B.BATCH_PRICE, 0.0)
    base = rows_of(got, pool)
    H.OUT = BANK / "idea_a_v2" / "c1" / "repeat"
    got, _ = H.run(None, {}, n_of, "rerank", B.BATCH_PRICE, 0.0)
    repeat = rows_of(got, pool)
    common = sorted(set(base) & set(repeat))
    z = {(q, r["cid"]): -float(r["z_rank"]) for q in common for r in base[q]}
    d = json.loads(zipfile.ZipFile(C.ROOT / "data" / "colab" / "e4_out" / "e4_out.zip").read("scores.json"))
    e4_all = dict(zip((tuple(p) for p in d["pairs"]), d["trained"]))
    ids = {i: k for k, i in enumerate((MODEL / "ids.txt").read_text(encoding="utf-8").split("\n"))}
    D = np.load(MODEL / "L2.npy", mmap_mode="r")
    v = np.load(BANK / "idea_a_v2" / "b_query_vectors.npz", allow_pickle=False)
    Q = {str(i): x for i, x in zip(v["ids"], v["v"])}
    b = {k: float(Q[k[0]] @ np.asarray(D[ids[k[1]]])) for k in z}
    e4 = {k: e4_all[k] for k in z}
    pairs = list(z)
    scores = {"search": z, "model_b": b, "verifier": e4, "search+b": rank_mean(pairs, z, b), "search+b+verifier": rank_mean(pairs, z, b, e4)}
    # which queries overlap training? same evidence the critic used
    split = json.loads((C.ROOT / "data" / "kaggle" / "idea_a_lora_in" / "split_manifest.json").read_text(encoding="utf-8"))
    train_fam = {fam.get(e[k], e[k]) for e in split["train"] for k in e if isinstance(e[k], str) and e[k] in ids}
    clean = {q for q in common if fam.get(q, q) not in train_fam}
    rep = {"kind": "Simulation on existing labels, development only, cross-fitted cut. Verdicts could change with fewer neighbours. Agreement with a baseline is not accuracy.", "queries": len(common), "queries_outside_training_families": len(clean), "krw_per_usd_assumed": KRW,
           "repeat_all_read": {"list_items_kept": round((lambda g: g["kept"] / g["total"])(apply(base, repeat, z, min(z.values()), fam, common)), 4)}, "cascade": {}}
    for name, s in scores.items():
        rep["cascade"][name] = {"all": [crossfit(base, repeat, s, n, fam, common, None) for n in READ], "clean": [crossfit(base, repeat, s, n, fam, common, clean) for n in READ]}
    # are Haiku's own flips concentrated where a local score is unsure?
    x = {(q, r["cid"]): r["verdict"] for q in common for r in base[q]}
    y = {(q, r["cid"]): r["verdict"] for q in common for r in repeat[q]}
    s = scores["search+b+verifier"]
    order = sorted(pairs, key=lambda k: s[k])
    rep["flips_by_score_fifth"] = [round(sum((x[k] == "exact") != (y[k] == "exact") for k in order[i * len(order) // 5:(i + 1) * len(order) // 5]) / max(1, len(order) // 5), 4) for i in range(5)]
    rep["baseline_exact_by_score_fifth"] = [round(sum(x[k] == "exact" for k in order[i * len(order) // 5:(i + 1) * len(order) // 5]) / max(1, len(order) // 5), 4) for i in range(5)]
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
