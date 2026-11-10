"""POST HOC figures for the list production actually shows (deviation 98: D1 only) on the bank-eval4 judged pool.

python -m bank.precision_d1only   # writes results/pilot/bank_precision_d1only.json

Reads existing judgments only, makes no LLM call and cannot change the deviation 97 outcome. D1-only results that were never in the
judged pool (R20 and R20+D top-5) are left out of the shares and counted in `unjudged`.
"""
import json
from collections import Counter

import polars as pl

from bank import eval as ev
from bank.answer import build_index, display
from bank.fetch import BANK
from bank.precision_fix import EVAL4, SHOW, category, good_share, judged_lookup, load_queries, paired_diff_ci
from pilot import config as C

OUT = C.ROOT / "results" / "pilot" / "bank_precision_d1only.json"


def main() -> None:
    qs = load_queries()
    lists = json.loads((EVAL4 / "rankings.json").read_text(encoding="utf-8"))
    idx = build_index(pl.read_parquet(BANK / "rerank_final.parquet"))
    raw = {q: [c["cid"] for c in display(idx[q], True)["similar"][:SHOW]] for q in qs}
    J = judged_lookup(ev.pairs_of({**lists, "D1": raw}), [EVAL4 / "judg" / "test"])
    d1 = {q: [c for c in raw[q] if (q, c) in J] for q in qs}
    unjudged = sum(len(raw[q]) - len(d1[q]) for q in qs)
    r20 = {q: lists["R20"][q] for q in qs}
    out: dict = {"note": "post hoc, not part of the deviation 95 rule", "n_queries": len(qs), "unjudged": unjudged,
                 "displayed_D1_judged": sum(map(len, d1.values())), "displayed_R20": sum(map(len, r20.values())),
                 "no_analog_share_D1": sum(not raw[q] for q in qs) / len(qs)}
    for tag, flag in (("OR_flags", "y_or"), ("AND_flags", "y_and")):
        good = {k: v["final"] >= 2 and not v[flag] for k, v in J.items()}
        out[tag] = {"good_share_R20": good_share(r20, good, qs), "good_share_D1": good_share(d1, good, qs),
                    "diff_D1_minus_R20": paired_diff_ci(d1, r20, good, qs)}
    out["categories"] = {name: dict(Counter(category(J[(q, c)]["final"], J[(q, c)]["y_or"]) for q in qs for c in ls[q]))
                         for name, ls in (("R20", r20), ("D1", d1))}
    # Deviation 97 quoted 0.766 for D1 only: that reading uses the T2 flags of the test run, production uses the separate full-bank T2 run.
    detail = json.loads((EVAL4 / "pipeline_detail.json").read_text(encoding="utf-8"))
    test_flags = {q: set(detail[q]["D1_template"]) for q in qs}
    prod_flags = {q: {r["cid"] for r in idx[q] if r["t2"]} for q in qs}
    out["t2_run_stability"] = {"flagged_test_run": sum(map(len, test_flags.values())), "flagged_full_run": sum(map(len, prod_flags.values())),
                               "flagged_both": sum(len(test_flags[q] & prod_flags[q]) for q in qs),
                               "queries_with_different_flags": sum(test_flags[q] != prod_flags[q] for q in qs)}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
