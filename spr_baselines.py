"""Metadata baselines (no images): what a tag-based in-house system would return.

B_tag: candidates from other sibling clusters ranked by tag-set Jaccard, then same minorUnit, then
       same majorUnit (ties broken by a fixed hash so results are reproducible).
B_seg: structure baseline: same workbook segment neighbours first (position distance), then B_tag.
Both exclude the query's own sibling cluster and exact-copy group (copies are not analogs).

    from spr_baselines import load_items, tag_candidates
    .venv/Scripts/python.exe spr_baselines.py      # sanity stats on 200 held-out queries
"""

import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).parent
ITEMS = ROOT / "data" / "processed" / "items_em.parquet"


def load_items() -> pl.DataFrame:
    return pl.read_parquet(ITEMS)


def tag_candidates(items: pl.DataFrame, qid: str, k: int = 10) -> pl.DataFrame:
    q = items.filter(pl.col("id") == qid).row(0, named=True)
    qtags = set(q["tags"] or [])
    pool = items.filter((pl.col("sib_cluster") != q["sib_cluster"]) & (pl.col("dup_group") != q["dup_group"])
                        & (pl.col("majorUnit") == q["majorUnit"]))
    if not qtags:
        pool = pool.with_columns(jac=pl.lit(0.0))
    else:
        inter = pl.col("tags").list.set_intersection(list(qtags)).list.len()
        union = pl.col("tags").list.set_union(list(qtags)).list.len()
        pool = pool.with_columns(jac=(inter / union).fill_nan(0.0))
    return (pool.with_columns(same_minor=(pl.col("minorUnit") == q["minorUnit"]).cast(pl.Int8),
                              tie=pl.col("id").hash(7))
                .sort(["jac", "same_minor", "tie"], descending=[True, True, False])
                .head(k).select("id", "workbookId", "jac", "same_minor"))


def seg_candidates(items: pl.DataFrame, qid: str, k: int = 10) -> pl.DataFrame:
    q = items.filter(pl.col("id") == qid).row(0, named=True)
    same = (items.filter((pl.col("segment") == q["segment"]) & (pl.col("id") != qid)
                         & (pl.col("dup_group") != q["dup_group"]))
                 .select("id", "workbookId").with_columns(jac=pl.lit(1.0), same_minor=pl.lit(1, pl.Int8)))
    rest = tag_candidates(items, qid, k)
    return pl.concat([same.head(k), rest.filter(~pl.col("id").is_in(same["id"].implode()))]).head(k)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    items = load_items()
    qs = (items.filter(pl.col("heldout") & ~pl.col("cross_copy") & (pl.col("school") == "middle"))
               .sample(200, seed=1)["id"].to_list())
    top1 = [tag_candidates(items, q, 10) for q in qs]
    exact = sum(t.height > 0 and t["jac"][0] == 1.0 for t in top1)
    ties = sum(t.height == 10 and t["jac"][9] == 1.0 for t in top1)
    print(f"B_tag on 200 held-out middle queries: top-1 has identical tag set in {exact}/200; "
          f"all 10 candidates tie at Jaccard 1.0 in {ties}/200 (ranking among them is arbitrary)")


if __name__ == "__main__":
    main()
