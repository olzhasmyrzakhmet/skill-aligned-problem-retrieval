"""Hypotheses H1 and H3 (research/idea_a_hypotheses_20261105.md): "very close" only, and the trained model with a score cut. Descriptive, outside the acceptance rule.

python -m bank.idea_a_h1 [L2_DIR]      after bank.idea_a_eval judge -> results/pilot/idea_a_h1.json; L2_DIR holds L2.npy, L2.q.npy, ids.txt, q_ids.txt

No new judging: "exact" sorts first in the display order, so an exact-only list is the start of the A list the judge already saw. H3 lists are parts of the B1 list.
A judge "review" counts as not yes, as in bank.idea_a_eval.score until the user resolves it.
"""
import json
import sys

import polars as pl

from bank import idea_a_bank as B
from bank import idea_a_eval as E
from pilot import config as C

REPORT = C.ROOT / "results" / "pilot" / "idea_a_h1.json"
YES = {"exact", "ok"}
H3_CUT = 0.7021  # fixed on validation before any evaluation result; never changed afterwards


def summarize(lists: dict[str, list[str]], verdict: dict[tuple[str, str], str]) -> dict:
    """lists: every test query, empty list included. verdict: the judge's verdict per shown pair."""
    pairs = [(q, c) for q, v in lists.items() for c in v]
    yes = [p for p in pairs if verdict[p] in YES]
    useful = {q for q, _ in yes}
    n = len(lists)
    return {"queries": n, "shown": len(pairs), "yes": len(yes), "yes_share_of_shown": round(len(yes) / len(pairs), 4) if pairs else None,
            "exact_by_judge": sum(verdict[p] == "exact" for p in pairs), "mean_yes_at_5": round(len(yes) / n, 4), "share_of_queries_with_a_yes": round(len(useful) / n, 4), "mean_shown": round(len(pairs) / n, 4)}


def exact_only(listed: dict[str, list[str]], labels: dict[tuple[str, str], dict], no_copy: bool = False) -> dict[str, list[str]]:
    """Keep the labeler's exact results of each list, optionally without numeric copies."""
    out = {}
    for q, cs in listed.items():
        keep = [c for c in cs if labels[(q, c)]["verdict"] == "exact"]
        out[q] = [c for c in keep if labels[(q, c)]["relation"] != "copy"] if no_copy else keep
    return out


def score_cut(listed: dict[str, list[str]], score: dict[tuple[str, str], float], cut: float) -> dict[str, list[str]]:
    return {q: [c for c in cs if score[(q, c)] >= cut] for q, cs in listed.items()}


def cosines(folder, listed: dict[str, list[str]]) -> dict[tuple[str, str], float]:
    from pathlib import Path
    import numpy as np
    f = Path(folder)
    ids = {i: k for k, i in enumerate((f / "ids.txt").read_text(encoding="utf-8").split("\n"))}
    qs = {i: k for k, i in enumerate((f / "q_ids.txt").read_text(encoding="utf-8").split("\n"))}
    D, Q = np.load(f / "L2.npy", mmap_mode="r"), np.load(f / "L2.q.npy", mmap_mode="r")
    return {(q, c): float(np.dot(Q[qs[q]], D[ids[c]])) for q, cs in listed.items() for c in cs}


def main() -> None:
    L = json.loads(E.LISTS.read_text(encoding="utf-8"))
    verdict = {(r["qid"], r["cid"]): r["verdict"] for r in pl.read_parquet(E.RES_J).iter_rows(named=True)}
    res = {"note": "Descriptive. H1 was found on the check set; it needs the reserve pairs to be confirmed. The judge shares the labeler's scale."}
    for sys_name, path in (("A0", B.RES), ("A1", E.RES_L2)):
        labels = {(r["qid"], r["cid"]): r for r in pl.read_parquet(path).iter_rows(named=True)}
        res[sys_name] = {"all_yes": summarize(L[sys_name], verdict),
                         "exact_only": summarize(exact_only(L[sys_name], labels), verdict),
                         "exact_no_copy": summarize(exact_only(L[sys_name], labels, True), verdict)}
    if len(sys.argv) > 1:
        score = cosines(sys.argv[1], L["B1"])
        res["B1"] = {"all": summarize(L["B1"], verdict), "cut": H3_CUT, "score_cut": summarize(score_cut(L["B1"], score, H3_CUT), verdict),
                     "top_1": summarize({q: v[:1] for q, v in L["B1"].items()}, verdict)}
        res["B0"] = {"all": summarize(L["B0"], verdict), "top_1": summarize({q: v[:1] for q, v in L["B0"].items()}, verdict)}
    REPORT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
