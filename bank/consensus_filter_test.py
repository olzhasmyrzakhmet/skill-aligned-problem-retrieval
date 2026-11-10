"""Fresh test of list F, deviation 206: the production list keeping grade 3 results and only those grade 2 results also found by DT.

python -m bank.consensus_filter_test queries
python -m bank.consensus_filter_test judge      # judges P's results only: F is a subset of P
python -m bank.consensus_filter_test recover    # collects a submitted batch; sends nothing new
python -m bank.consensus_filter_test report     # results/pilot/consensus_filter_eval11.json
"""
import json
import sys

import polars as pl

from bank import consensus_test as T
from bank import eval as ev
from bank.fetch import BANK
from bank.precision_fix import category, judged_lookup
from pilot import config as C

EVAL11 = BANK / "eval11"
T.EVAL10 = EVAL11  # same stages on a fresh folder
T.CAP = 3.5
RES = C.ROOT / "results" / "pilot" / "consensus_filter_eval11.json"


def filter_f(p: list[str], dt: list[str], grade: dict[str, int]) -> list[str]:
    """Keep P's order: grade 3 stays, grade 2 stays only when DT also shows it."""
    d = set(dt)
    return [c for c in p if grade.get(c) == 3 or c in d]


def stage_queries() -> None:
    f = EVAL11 / "queries.json"
    if f.exists():
        sys.exit("queries.json exists: the list is fixed")
    from bank import dna
    from bank.reserved import reserved_workbooks
    d = ev.load_all()
    items = pl.read_parquet(BANK / "items.parquet")
    res = reserved_workbooks(items["workbookId"].to_list())
    wb = dict(items.select("id", "workbookId").iter_rows())
    have = set(pl.read_parquet(BANK / "rerank_dt.parquet")["qid"].unique().to_list()) & set(d["rr"]["qid"].unique().to_list())
    usable = {i for i in have if len(d["text"].get(i) or "") >= ev.MIN_CHARS and (BANK / "crops" / f"{i}.webp").exists() and wb.get(i) not in res}
    old = dna.all_eval_uuids() | dna.eval_ids()
    qs = ev.choose_queries(d["sem"], usable - old, 80, "bank-eval11")
    per = {s: sum(d["sem"][q] == s for q in qs) for s in ev.SEMESTERS}
    EVAL11.mkdir(exist_ok=True)
    f.write_text(json.dumps({"rule": "deviation 206: prefix bank-eval11, n=80, even across semesters, not in reserved workbooks, excludes every earlier set including eval10", "per_semester": per,
                             "n_excluded": len(old), "overlap_with_excluded": sorted(set(qs) & old), "queries": qs}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(qs), per, "overlap", sorted(set(qs) & old))


def stage_report() -> dict:
    T.setup_io()
    qs = T.load_queries()
    lists = json.loads((EVAL11 / "rankings.json").read_text(encoding="utf-8"))
    pairs = ev.pairs_of({"P": lists["P"]})
    J = judged_lookup(pairs, [EVAL11 / "judg" / T.POOL])
    assert len(J) == len(pairs), f"unjudged pairs: {len(pairs) - len(J)}"
    rows = pl.read_parquet(BANK / "rerank_final.parquet").filter(pl.col("qid").is_in(qs)).select("qid", "cid", "grade")
    grade: dict[str, dict[str, int]] = {}
    for q, c, g in rows.iter_rows():
        grade.setdefault(q, {})[c] = g
    F = {q: filter_f(lists["P"][q], lists["DT"][q], grade[q]) for q in qs}
    good = {k: category(v["final"], v["y_or"]) == "good" for k, v in J.items()}
    counts = lambda ls: {q: (sum(good[(q, c)] for c in ls[q]), len(ls[q])) for q in qs}
    cf, cp = counts(F), counts(lists["P"])
    d = T.diff_ci(cf, cp, qs)

    def stats(ls: dict[str, list[str]]) -> dict:
        ks = [(q, c) for q in qs for c in ls[q]]
        n = len(ks)
        cats = [category(J[k]["final"], J[k]["y_or"]) for k in ks]
        return {"shown": n, "good": cats.count("good") / n, "template": cats.count("template") / n, "wrong": cats.count("wrong") / n, "good_count": cats.count("good"),
                "good_per_query": cats.count("good") / len(qs), "good_both_must_flag": sum(J[k]["final"] >= 2 and not J[k]["y_and"] for k in ks) / n, "queries_with_result": sum(bool(ls[q]) for q in qs) / len(qs)}

    sf, sp = stats(F), stats(lists["P"])
    rule = {"good_difference_at_least_005": d["delta"] >= 0.05, "difference_ci_above_0": d["ci_lo"] > 0, "wrong_at_most_010": sf["wrong"] <= 0.10, "queries_with_result_at_least_70pct": sf["queries_with_result"] >= 0.70}
    rule["FILTER_holds"] = all(rule.values())
    out = {"note": "deviation 206, 80 new queries, LLM judges", "F": sf, "P": sp, "F_minus_P_good": d, "rule": rule, "usd": round(ev.spent_usd(), 3)}
    RES.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    {"queries": stage_queries, "judge": T.stage_judge, "recover": T.stage_recover, "report": stage_report}[sys.argv[1]]()
