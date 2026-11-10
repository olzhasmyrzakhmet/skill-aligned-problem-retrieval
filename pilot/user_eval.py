"""Turn the user's annotation exports into results/pilot/spot_check.json (input of pilot.gate) and user_pairs_summary.json.

python -m pilot.user_eval spot  <user_spot_answers.json>  [--out path] [--gold-judgments path]
python -m pilot.user_eval pairs <user_pairs_answers.json> [--out path]
Ids come from the frozen key files, not from the export. Ungraded pairs stop the run unless --allow-partial.
"""
import argparse
import json
import sys
from pathlib import Path

import polars as pl

from pilot import config as C
from pilot.check_judgments import GOLD
from pilot.eval_gold import final_grades, spot_check, top_lists
from pilot.pools import nbrs_path


def graded(path: str) -> tuple[dict[str, float], list[str]]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return {r["pair_id"]: float(r["grade"]) for r in rows if r.get("grade") is not None}, [r["pair_id"] for r in rows if r.get("grade") is None]


def spot(a) -> None:
    grades, missing = graded(a.path)
    key = json.loads((GOLD / "user_spot.json").read_text(encoding="utf-8"))
    ids = {k["pair_id"]: (k["query_id"], k["cand_id"]) for k in key}
    unknown = sorted(set(grades) - set(ids))
    absent = sorted((set(ids) - set(grades)))
    if unknown or (absent and not a.allow_partial):
        sys.exit(f"unknown pairs {unknown}; ungraded {len(absent)} of {len(ids)}")
    j = final_grades(pl.read_parquet(a.gold_judgments))
    lists = {s: top_lists(pl.read_parquet(nbrs_path(s))) for s in ("L_txt", "C_co")}
    res = spot_check({ids[p]: g for p, g in grades.items()}, j, lists)
    res["n_ungraded"] = len(absent)
    Path(a.out or C.RES_DIR / "spot_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("spot_check written", {"n_pairs": res["n_pairs"], "n_ungraded": len(absent)})


def pairs(a) -> None:
    grades, missing = graded(a.path)
    key = json.loads((GOLD / "user_pairs_key.json").read_text(encoding="utf-8"))
    by: dict[str, list[float]] = {}
    for k in key:
        if k["pair_id"] in grades:
            by.setdefault(k["pair_type"], []).append(grades[k["pair_id"]])
    res = {"n_graded": sum(map(len, by.values())), "n_key": len(key), "by_type": {t: {"n": len(v), "mean": sum(v) / len(v), "share_ge2": sum(x >= 2 for x in v) / len(v)} for t, v in by.items()}}
    Path(a.out or C.RES_DIR / "user_pairs_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["spot", "pairs"])
    ap.add_argument("path")
    ap.add_argument("--out")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--gold-judgments", default=str(GOLD / "gold_judgments.parquet"))
    args = ap.parse_args()
    {"spot": spot, "pairs": pairs}[args.kind](args)
