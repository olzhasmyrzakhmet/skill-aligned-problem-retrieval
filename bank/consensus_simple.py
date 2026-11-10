"""Baseline for list F found by the critic: the production list keeping grade 3 and grade 2 results in the text top-3. Post hoc: k=3 was chosen after eval11 was read.

python -m bank.consensus_simple   # results/pilot/consensus_simple.json

No new judging: every result is already judged in P's pool, and no second system is needed.
"""
import json

import polars as pl

from bank import consensus_test as T
from bank import eval as ev
from bank.consensus_filter_test import EVAL11, filter_f
from bank.fetch import BANK
from bank.precision_fix import category, judged_lookup
from pilot import config as C

OUT = C.ROOT / "results" / "pilot" / "consensus_simple.json"
K = 3


def simple_list(p: list[str], grade: dict[str, int], z: dict[str, int], k: int = K) -> list[str]:
    return [c for c in p if grade.get(c) == 3 or z.get(c, 99) <= k]


def main() -> None:
    qs = json.loads((EVAL11 / "queries.json").read_text(encoding="utf-8"))["queries"]
    lists = json.loads((EVAL11 / "rankings.json").read_text(encoding="utf-8"))
    J = judged_lookup(ev.pairs_of({"P": lists["P"]}), [EVAL11 / "judg" / T.POOL])
    grade: dict[str, dict[str, int]] = {}
    z: dict[str, dict[str, int]] = {}
    for q, c, g, r in pl.read_parquet(BANK / "rerank_final.parquet").filter(pl.col("qid").is_in(qs)).select("qid", "cid", "grade", "z_rank").iter_rows():
        grade.setdefault(q, {})[c] = g
        z.setdefault(q, {})[c] = r
    F = {q: filter_f(lists["P"][q], lists["DT"][q], grade[q]) for q in qs}
    S = {q: simple_list(lists["P"][q], grade[q], z[q]) for q in qs}
    good = {k: category(v["final"], v["y_or"]) == "good" for k, v in J.items()}

    def stats(ls: dict[str, list[str]]) -> dict:
        ks = [(q, c) for q in qs for c in ls[q]]
        cats = [category(J[k]["final"], J[k]["y_or"]) for k in ks]
        n = len(ks)
        return {"shown": n, "good": cats.count("good") / n, "template": cats.count("template") / n, "wrong": cats.count("wrong") / n, "good_count": cats.count("good"),
                "good_per_query": cats.count("good") / len(qs), "both_must_flag": sum(J[k]["final"] >= 2 and not J[k]["y_and"] for k in ks) / n,
                "queries_with_result": sum(bool(ls[q]) for q in qs) / len(qs), "queries_with_good": sum(any(good[(q, c)] for c in ls[q]) for q in qs)}

    counts = lambda ls: {q: (sum(good[(q, c)] for c in ls[q]), len(ls[q])) for q in qs}
    out = {"note": "post hoc baseline, k chosen after reading eval11; no rule tested it", "P": stats(lists["P"]), "F": stats(F), "simple": stats(S),
           "simple_minus_P": T.diff_ci(counts(S), counts(lists["P"]), qs), "F_minus_simple": T.diff_ci(counts(F), counts(S), qs)}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
