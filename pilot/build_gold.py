"""Merge judge TSVs into data/gold/gold_judgments.parquet (input of pilot.eval_gold) and results/pilot/gold_qc.json.

Flag merge (deviation 72, fixed before any gold metric): isomorph / copy = flagged by A OR B (OR C on third-pass pairs).
iso_and / copy_and keep the AND version for the sensitivity run. Grades stay a, b, c; final is computed by eval_gold.
"""
import json

import polars as pl

from pilot import config as C
from pilot.check_judgments import GOLD, check, packet_ids
from pilot.eval_gold import final_grades, weighted_kappa
from pilot.judge_small import read_tsv


def load(folder: str, pat: str = "*.tsv") -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in sorted((GOLD / f"judgments_{folder}").glob(pat)):
        out.update(read_tsv(f))
    return out


def build() -> pl.DataFrame:
    tasks = pl.read_parquet(GOLD / "tasks_gold.parquet")
    a, b, c = load("A"), load("B"), load("C")
    rows = []
    for pid, q, cid in tasks.select("pair_id", "query_id", "cand_id").iter_rows():
        ra, rb, rc = a[pid], b[pid], c.get(pid)
        flags = lambda i: [r[i] == "1" for r in (ra, rb, rc) if r]
        rows.append({"pair_id": pid, "qid": q, "cid": cid, "a": float(ra[1]), "b": float(rb[1]), "c": float(rc[1]) if rc else None,
                     "isomorph": any(flags(2)), "copy": any(flags(3)), "iso_and": all(flags(2)), "copy_and": all(flags(3))})
    return pl.DataFrame(rows, schema_overrides={"c": pl.Float64})


def adversarial() -> dict:
    key = json.loads((GOLD / "adv_key.json").read_text(encoding="utf-8"))
    res = {}
    for name, folder in (("A", "adv"), ("B", "adv_B")):
        j = load(folder)
        story = [int(j[k["pair_id"]][1]) for k in key if k["kind"].startswith("same_story")]
        method = [int(j[k["pair_id"]][1]) for k in key if not k["kind"].startswith("same_story")]
        res[name] = {"same_story_n": len(story), "same_story_grade_gt1": sum(g > 1 for g in story),
                     "diff_story_same_method_n": len(method), "grade3": sum(g == 3 for g in method), "grade_ge2": sum(g >= 2 for g in method)}
    res["note"] = "Expectations rest on a lexical story proxy and on method classes; a method class is coarser than grade 3, so grade 2 on same-method pairs is not a judge error. Indicative only."
    return res


def main() -> None:
    for d, sub in (("A", "packets"), ("B", "packets")):
        for p in sorted((GOLD / sub).glob("g*.md")):
            errs = check(GOLD / f"judgments_{d}" / f"{p.stem}.tsv", packet_ids(p))
            if errs:
                raise SystemExit(f"{d}/{p.stem}: {errs}")
    j = build()
    final_grades(j)  # raises if a third pass is missing
    j.write_parquet(GOLD / "gold_judgments.parquet")
    a, h = load("A"), load("H")
    sh = sorted(h)
    route = {d: weighted_kappa([int(v[1]) for _, v in sorted(read_tsv(GOLD / f"judgments_{d}" / "g01.tsv").items())],
                               [int(v[1]) for _, v in sorted(read_tsv(GOLD / f"judgments_route_{d}" / "g01.tsv").items())]) for d in "AB"}
    qc = {"n_pairs": j.height, "third_pass_pairs": int(j["c"].is_not_null().sum()),
          "kappa_AB": weighted_kappa(j["a"].to_numpy(), j["b"].to_numpy()),
          "isomorph_or": int(j["isomorph"].sum()), "isomorph_and": int(j["iso_and"].sum()), "copy_or": int(j["copy"].sum()), "copy_and": int(j["copy_and"].sum()),
          "kappa_A_with_vs_without_solution": weighted_kappa([int(a[i][1]) for i in sh], [int(h[i][1]) for i in sh]), "n_hidden": len(sh),
          "route_check_kappa_agent_vs_api_g01": route, "adversarial": adversarial()}
    (C.RES_DIR / "gold_qc.json").write_text(json.dumps(qc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(qc, ensure_ascii=False))


if __name__ == "__main__":
    main()
