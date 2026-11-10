"""Exploratory breakdown of displayed-list precision on the bank evaluation sets. Post hoc; read-only. Not a pass/fail result."""
import json
from collections import Counter
from pathlib import Path

import polars as pl

from pilot import config as C

BANK = C.ROOT / "data" / "bank"


def judged(folder: str) -> pl.DataFrame:
    """All stored judged pairs for a set: qid, cid, a, b, final, iso, copy, reason texts if present."""
    d = BANK / folder
    frames = [pl.read_parquet(p) for p in sorted(d.rglob("*judgments*.parquet"))]
    if not frames:
        raise SystemExit(f"no judgments in {folder}")
    print(folder, [(p.name, pl.read_parquet(p).columns[:10], pl.read_parquet(p).height) for p in sorted(d.rglob("*judgments*.parquet"))])
    return pl.concat(frames, how="diagonal_relaxed").unique(["qid", "cid"], keep="first")


def main() -> None:
    rr = pl.read_parquet(BANK / "rerank.parquet")
    for folder, qfile in (("eval", "queries.json"), ("eval3", "queries.json")):
        j = judged(folder)
        qs = json.loads((BANK / folder / qfile).read_text(encoding="utf-8"))
        qs = qs["queries"] if isinstance(qs, dict) else qs
        J = {(r["qid"], r["cid"]): r for r in j.iter_rows(named=True)}
        fcol = "final" if "final" in j.columns else None
        rows = []
        for q in qs:
            g = rr.filter((pl.col("qid") == q)).sort("new_rank")
            sim = g.filter((pl.col("grade") >= 2) & (pl.col("template") == 0))
            nonflag = sim.height
            for pos, r in enumerate(sim.head(5).iter_rows(named=True), 1):
                x = J.get((q, r["cid"]))
                rows.append({"q": q, "pos": pos, "h": r["grade"], "n_sim": nonflag, "judged": x is not None,
                             "final": x[fcol] if x else None, "tpl": bool(x["isomorph"] or x["copy"]) if x else None})
        d = pl.DataFrame(rows, schema_overrides={"final": pl.Float64})
        k = d.filter(pl.col("judged"))
        cat = lambda r: "template" if r["tpl"] else ("good" if r["final"] >= 2 else "wrong")
        k = k.with_columns(pl.struct("tpl", "final").map_elements(cat, return_dtype=pl.String).alias("cat"))
        print(f"\n=== {folder}: displayed {d.height}, judged {k.height}")
        print("overall", dict(Counter(k["cat"].to_list())), "good share", round(k.filter(pl.col('cat') == 'good').height / k.height, 3))
        for name, f in (("Haiku grade 3", pl.col("h") == 3), ("Haiku grade 2", pl.col("h") == 2), ("rank 1", pl.col("pos") == 1), ("rank 1-3", pl.col("pos") <= 3), ("rank 4-5", pl.col("pos") >= 4)):
            s = k.filter(f)
            print(f"  {name}: n={s.height}", dict(Counter(s["cat"].to_list())), "good", round(s.filter(pl.col('cat') == 'good').height / max(s.height, 1), 3))
        qg = k.group_by("q").agg((pl.col("cat") == "good").sum().alias("good"), pl.len().alias("n"), (pl.col("cat") == "template").sum().alias("tpl"), (pl.col("cat") == "wrong").sum().alias("wrong"))
        print("  queries:", qg.height, "with 0 good", qg.filter(pl.col("good") == 0).height, "with >=3 good", qg.filter(pl.col("good") >= 3).height, "all good", qg.filter(pl.col("good") == pl.col("n")).height)
        print("  template in half+ of list:", qg.filter(pl.col("tpl") * 2 >= pl.col("n")).height, "wrong in half+:", qg.filter(pl.col("wrong") * 2 >= pl.col("n")).height)
        three = k.filter(pl.col("h") == 3).group_by("q").len().height
        print("  queries with at least one displayed grade-3:", three, "of", qg.height)
    s = rr.group_by("qid").agg(((pl.col("grade") >= 2) & (pl.col("template") == 0)).sum().alias("sim"), ((pl.col("grade") == 3) & (pl.col("template") == 0)).sum().alias("g3"))
    print("\nbank: mean Haiku grade>=2 non-template in top-20", round(s["sim"].mean(), 1), "median", s["sim"].median(), "grade3 mean", round(s["g3"].mean(), 1), "share with no grade3", round((s["g3"] == 0).mean(), 3))


if __name__ == "__main__":
    main()
