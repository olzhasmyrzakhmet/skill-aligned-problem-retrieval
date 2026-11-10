"""Does agreement between two systems predict quality? Development only, on the judged eval9 pool; no LLM calls.

python -m bank.consensus_dev   # writes results/pilot/consensus_dev.json

A result found by both P and DT is compared with one found by only one of them. Post hoc on a used set: it can only suggest a rule for a fresh test.
"""
import json

import numpy as np

from bank import eval as ev
from bank.fetch import BANK
from bank.precision_fix import judged_lookup
from pilot import config as C

EVAL9 = BANK / "eval9"
OUT = C.ROOT / "results" / "pilot" / "consensus_dev.json"
SHOW = 5


def category(j: dict) -> str:
    return "template" if j["y_or"] else ("good" if j["final"] >= 2 else "wrong")


def shares(pairs: list[tuple[str, str]], J: dict) -> dict:
    cats = [category(J[k]) for k in pairs if k in J]
    n = len(cats)
    return {"n": n, "unjudged": len(pairs) - n, "good": cats.count("good") / n if n else None, "template": cats.count("template") / n if n else None,
            "wrong": cats.count("wrong") / n if n else None, "good_both_must_flag": sum(J[k]["final"] >= 2 and not J[k]["y_and"] for k in pairs if k in J) / n if n else None}


def main() -> None:
    lists = json.loads((EVAL9 / "rankings_all.json").read_text(encoding="utf-8"))
    J = judged_lookup(ev.pairs_of(lists), [EVAL9 / "judg" / "pool"])
    qs = sorted(lists["P"])
    both, ponly, donly = [], [], []
    consensus, ordered = {}, {}
    for q in qs:
        p, d = lists["P"].get(q, []), lists["DT"].get(q, [])
        shared = [c for c in p if c in d]
        both += [(q, c) for c in shared]
        ponly += [(q, c) for c in p if c not in d]
        donly += [(q, c) for c in d if c not in p]
        consensus[q] = shared[:SHOW]
        ordered[q] = (shared + [c for c in p if c not in shared])[:SHOW]
    out = {"note": "development only, used set, post hoc", "n_queries": len(qs), "in_both": shares(both, J), "P_only": shares(ponly, J), "DT_only": shares(donly, J),
           "queries_with_any_shared": sum(bool(v) for v in consensus.values()), "shared_per_query": float(np.mean([len(v) for v in consensus.values()]))}
    ndcg_rows = ev.judgment_frame(["pool"], ev.pairs_of({"P": lists["P"], "C": ordered})) if False else None
    out["P_reordered_shared_first_top1"] = shares([(q, v[0]) for q, v in ordered.items() if v], J)
    out["P_top1"] = shares([(q, lists["P"][q][0]) for q in qs if lists["P"].get(q)], J)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
