"""Where precision goes on the production list: the same results under four readings, and where wrong results gather.

python -m bank.precision_breakdown   # writes results/pilot/precision_breakdown.json

Reads existing judgments of the P lists in eval8 and eval9 only. Post hoc: no rule tested it, and the splits are patterns, not causes.
"""
import json

import polars as pl

from bank import eval as ev
from bank.fetch import BANK
from bank.precision_fix import judged_lookup
from pilot import config as C

OUT = C.ROOT / "results" / "pilot" / "precision_breakdown.json"


def load_rows() -> list[dict]:
    rows = []
    for name in ("eval8", "eval9"):
        d = BANK / name
        lists = json.loads((d / "rankings.json").read_text(encoding="utf-8"))
        J = judged_lookup(ev.pairs_of(lists), [d / "judg" / "pool"])
        for q, cs in lists["P"].items():
            rows += [{"set": name, "q": q, "c": c, "pos": k, "n": len(cs)} | J[(q, c)] for k, c in enumerate(cs, 1) if (q, c) in J]
    return rows


def stats(rows: list[dict]) -> dict:
    n = len(rows)
    share = lambda f: sum(map(f, rows)) / n if n else None
    return {"n": n, "same_idea_templates_count": share(lambda r: r["final"] >= 2), "good_both_must_flag": share(lambda r: r["final"] >= 2 and not r["y_and"]),
            "good_one_flag_enough": share(lambda r: r["final"] >= 2 and not r["y_or"]), "near_same_technique_no_flag": share(lambda r: r["final"] >= 2.5 and not r["y_or"]),
            "wrong": share(lambda r: r["final"] < 2)}


def main() -> None:
    rows = load_rows()
    ok = dict(pl.read_parquet(BANK / "dna" / "dna.parquet").select("id", "answer_ok").iter_rows())
    fig = dict(pl.read_parquet(BANK / "figures.parquet").select("id", "has_figure").iter_rows())
    sem = dict(pl.read_parquet(BANK / "items.parquet").select("id", "majorUnit").iter_rows())
    splits = {"figure_query_yes": lambda r: bool(fig.get(r["q"])), "figure_query_no": lambda r: not fig.get(r["q"]), "list_short": lambda r: r["n"] < 5, "list_full": lambda r: r["n"] == 5,
              "llm_answer_differs": lambda r: ok.get(r["q"]) is False, "llm_answer_matches": lambda r: ok.get(r["q"]) is True}
    out = {"note": "post hoc, production lists of eval8 and eval9, LLM judges", "all": stats(rows), "by_set": {s: stats([r for r in rows if r["set"] == s]) for s in ("eval8", "eval9")},
           "flagged_by_either": sum(r["y_or"] for r in rows), "flagged_by_both": sum(r["y_and"] for r in rows), "splits": {k: stats([r for r in rows if f(r)]) for k, f in splits.items()},
           "by_semester": {s: stats([r for r in rows if sem.get(r["q"]) == s]) for s in sorted({sem.get(r["q"]) for r in rows})}}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["all"], indent=1), "flags", out["flagged_by_either"], out["flagged_by_both"])


if __name__ == "__main__":
    main()
