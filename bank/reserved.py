"""Shared split for the 11-03 experiments, fixed before either one ran (deviation 101).

python -m bank.reserved queries   # writes data/bank/eval6/queries.json once; refuses to overwrite

reserved_workbooks(): 15 of the bank's 101 workbooks, test-only for L2. eval6 queries come from the other workbooks, so neither experiment's
test set touches the other's training data.
"""
import hashlib
import json
import sys

import polars as pl

from bank import eval as ev
from bank.build_teacher import excluded_ids
from bank.fetch import BANK
from bank.precision_fix import load_sets, teacher_ids

N_RESERVED = 15
EVAL6 = BANK / "eval6"


def reserved_workbooks(workbooks) -> set[str]:
    return set(sorted(set(workbooks), key=lambda w: hashlib.sha256(f"bank-l2-reserved|{w}".encode()).hexdigest())[:N_RESERVED])


def choose_eval6() -> dict:
    f = EVAL6 / "queries.json"
    if f.exists():
        sys.exit("queries.json exists: the list is fixed")
    d = ev.load_all()
    items = pl.read_parquet(BANK / "items.parquet")
    res = reserved_workbooks(items["workbookId"].to_list())
    wb = dict(items.select("id", "workbookId").iter_rows())
    rq = set(d["rr"]["qid"].unique().to_list())
    usable = {i for i in rq if len(d["text"].get(i) or "") >= ev.MIN_CHARS and (BANK / "crops" / f"{i}.webp").exists() and wb.get(i) not in res}
    old = excluded_ids() | teacher_ids() | {q for v in load_sets().values() for q in v}
    qs = ev.choose_queries(d["sem"], usable - old, 40, "bank-eval6")
    per = {s: sum(d["sem"][q] == s for q in qs) for s in ev.SEMESTERS}
    EVAL6.mkdir(exist_ok=True)
    out = {"rule": "deviation 101: bank/eval.choose_queries, prefix bank-eval6, even across semesters, not in reserved workbooks, excludes all earlier sets; "
                   "chosen before any DNA output exists", "per_semester": per, "n_excluded": len(old), "overlap_with_excluded": sorted(set(qs) & old), "queries": qs}
    f.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["queries"]:
        o = choose_eval6()
        print(len(o["queries"]), o["per_semester"], "overlap", o["overlap_with_excluded"])
    else:
        sys.exit(__doc__)
