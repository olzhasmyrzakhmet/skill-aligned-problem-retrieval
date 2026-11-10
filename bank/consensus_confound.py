"""Is the consensus effect explained by something simpler? Report-only, computed after deviation 204's outcome was read.

python -m bank.consensus_confound   # results/pilot/consensus_confound.json

Compares shared and P-only results on eval10 (and eval9): within the same query, the same Haiku grade, the same list position.
"""
import json

import numpy as np
import polars as pl

from bank import eval as ev
from bank.fetch import BANK
from bank.precision_fix import judged_lookup
from pilot import config as C

OUT = C.ROOT / "results" / "pilot" / "consensus_confound.json"


def rows_of(name: str) -> list[dict]:
    d = BANK / name
    f = d / ("rankings_all.json" if (d / "rankings_all.json").exists() else "rankings.json")
    lists = json.loads(f.read_text(encoding="utf-8"))
    J = judged_lookup(ev.pairs_of({"P": lists["P"], "DT": lists["DT"]}), [d / "judg" / "pool"])
    out = []
    for q, p in lists["P"].items():
        dt = set(lists["DT"].get(q, []))
        out += [{"set": name, "q": q, "c": c, "pos": k, "shared": c in dt, "good": J[(q, c)]["final"] >= 2 and not J[(q, c)]["y_or"], "wrong": J[(q, c)]["final"] < 2} for k, c in enumerate(p, 1)]
    return out


def boot_within(rows: list[dict], n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean over queries having both tiers of (good share shared - good share P-only); bootstrap over queries."""
    by: dict[str, dict[bool, list[bool]]] = {}
    for r in rows:
        by.setdefault(r["q"], {True: [], False: []})[r["shared"]].append(r["good"])
    d = np.array([np.mean(v[True]) - np.mean(v[False]) for v in by.values() if v[True] and v[False]])
    b = np.random.default_rng(seed).choice(d, (n_boot, len(d))).mean(1)
    return {"queries": len(d), "mean_diff": float(d.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


def cell(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n, "good": sum(r["good"] for r in rows) / n if n else None, "wrong": sum(r["wrong"] for r in rows) / n if n else None}


def main() -> None:
    grade = {(q, c): g for q, c, g in pl.read_parquet(BANK / "rerank_final.parquet").select("qid", "cid", "grade").iter_rows()}
    out: dict = {"note": "report-only, after the outcome of deviation 204 was read"}
    all_rows = []
    for name in ("eval9", "eval10"):
        rows = rows_of(name)
        all_rows += rows
        out[name] = {"within_query": boot_within(rows), "shared": cell([r for r in rows if r["shared"]]), "P_only": cell([r for r in rows if not r["shared"]])}
    for r in all_rows:
        r["grade"] = grade.get((r["q"], r["c"]))
    out["pooled"] = {"within_query": boot_within(all_rows), "shared": cell([r for r in all_rows if r["shared"]]), "P_only": cell([r for r in all_rows if not r["shared"]])}
    out["by_haiku_grade"] = {str(g): {"shared": cell([r for r in all_rows if r["grade"] == g and r["shared"]]), "P_only": cell([r for r in all_rows if r["grade"] == g and not r["shared"]])} for g in (2, 3)}
    out["by_position"] = {str(p): {"shared": cell([r for r in all_rows if r["pos"] == p and r["shared"]]), "P_only": cell([r for r in all_rows if r["pos"] == p and not r["shared"]])} for p in range(1, 6)}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
