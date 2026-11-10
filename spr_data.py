"""Build the clean item table for elementary + middle originals, with dedup and a leak-free held-out split.

Writes data/processed/items_em.parquet with one row per original problem:
    id, inst, workbookId, school, page, solPage, number, tags (list[str]), tagset, majorUnit, minorUnit,
    answer (null if empty/placeholder), has_solution, sib_cluster, dup_key, dup_group, heldout, segment
Rules (from feasibility.md + company answers 2026-11-01):
- originals only (is_derived = false); derived-copy rows, so they are already excluded;
- placeholder answers like "[answer_not_matched]" are treated as missing;
- sibling workbooks = workbooks sharing >= MIN_SHARED (answer, tags) keys with long answers -> one cluster;
- dup_group = items with the same (answer, tags) key across workbooks (exact copies the clustering may miss);
- held-out split is by sibling cluster, so no copy of a held-out item can sit in the training part.

    .venv/Scripts/python.exe spr_data.py
"""

import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).parent
SRC = ROOT / "data" / "processed" / "problems_math.parquet"
WB = ROOT / "data" / "raw" / "workbooks" / "*.parquet"
OUT = ROOT / "data" / "processed" / "items_em.parquet"
MIN_LEN, MIN_SHARED, MAX_WB_PER_KEY, HELDOUT_SHARE, SEED = 15, 5, 50, 0.12, 20261101
PLACEHOLDER = r"^\[[a-z_]+\]$"


def union_find(pairs: list[tuple[str, str]]) -> dict[str, str]:
    par: dict[str, str] = {}

    def find(x: str) -> str:
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b in pairs:
        par.setdefault(a, a)
        par.setdefault(b, b)
        ra, rb = find(a), find(b)
        if ra != rb:
            par[max(ra, rb)] = min(ra, rb)
    return {w: find(w) for w in par}


def build() -> pl.DataFrame:
    wb = pl.read_parquet(WB, columns=["id", "instituteId"]).rename({"id": "workbookId", "instituteId": "inst"})
    df = (pl.read_parquet(SRC, columns=["id", "workbookId", "wb_school", "page", "solPage", "number", "align_number",
                                       "tags", "majorUnit", "minorUnit", "solution", "is_derived"])
          .filter(~pl.col("is_derived") & pl.col("wb_school").is_in(["elementary", "middle"]))
          .join(wb, on="workbookId", how="left")
          .with_columns(
              school=pl.col("wb_school"),
              tags=pl.col("tags").fill_null("").str.split(",").list.eval(pl.element().str.strip_chars())
                     .list.filter(pl.element() != "").list.sort(),
              answer=pl.when(pl.col("solution").fill_null("").str.strip_chars().str.to_lowercase()
                             .str.contains(PLACEHOLDER) | (pl.col("solution").fill_null("").str.strip_chars() == ""))
                       .then(None).otherwise(pl.col("solution").str.strip_chars()),
              has_solution=pl.col("solPage").is_not_null()))
    df = df.with_columns(tagset=pl.col("tags").list.join(","),
                         ans_norm=pl.col("answer").fill_null("").str.replace_all(r"\s+", "").str.to_lowercase())

    # exact-copy key: long answer + identical tag set
    df = df.with_columns(dup_key=pl.when(pl.col("ans_norm").str.len_chars() >= MIN_LEN)
                         .then(pl.concat_str(["ans_norm", "tagset"], separator="␟").hash()).otherwise(None))
    kw = df.filter(pl.col("dup_key").is_not_null()).select("dup_key", "workbookId").unique()
    n_wb = kw.group_by("dup_key").agg(n=pl.len())
    kw = kw.join(n_wb.filter(pl.col("n").is_between(2, MAX_WB_PER_KEY)), on="dup_key")
    pairs = (kw.join(kw, on="dup_key", suffix="_b").filter(pl.col("workbookId") < pl.col("workbookId_b"))
             .group_by("workbookId", "workbookId_b").agg(shared=pl.len()).filter(pl.col("shared") >= MIN_SHARED))
    cl = union_find(list(pairs.select("workbookId", "workbookId_b").iter_rows()))
    cl_df = pl.DataFrame({"workbookId": list(cl), "sib_cluster": list(cl.values())},
                         schema={"workbookId": pl.String, "sib_cluster": pl.String})
    df = (df.join(cl_df, on="workbookId", how="left")
            .with_columns(sib_cluster=pl.coalesce("sib_cluster", "workbookId")))

    # dup_group: items sharing an exact-copy key (single shared copies would chain most workbooks into one
    # unit, so the split is by sibling cluster and stray copies are flagged instead of merged)
    df = df.with_columns(dup_group=pl.coalesce(pl.col("dup_key").cast(pl.String), pl.col("id")),
                         split_unit=pl.col("sib_cluster"))

    # held-out split: random sibling clusters (seeded hash), ~HELDOUT_SHARE of items
    units = (df.group_by("split_unit").agg(n=pl.len())
               .with_columns(r=pl.col("split_unit").hash(SEED)).sort("r")
               .with_columns(cum=pl.col("n").cum_sum() / df.height))
    held = set(units.filter(pl.col("cum") <= HELDOUT_SHARE)["split_unit"].to_list())
    df = df.with_columns(heldout=pl.col("split_unit").is_in(list(held)))
    sides = (df.filter(pl.col("dup_key").is_not_null()).group_by("dup_key")
               .agg(cross=pl.col("heldout").n_unique() > 1))
    df = (df.join(sides, on="dup_key", how="left")
            .with_columns(cross_copy=pl.col("cross").fill_null(False)).drop("cross"))

    # structure segments: runs of identical (tags, minorUnit) in workbook order
    df = (df.sort("workbookId", "page", "align_number", "number")
            .with_columns(sig=pl.concat_str(["tagset", pl.col("minorUnit").cast(pl.String).fill_null("")], separator="|"))
            .with_columns(brk=(pl.col("sig") != pl.col("sig").shift(1).over("workbookId")).fill_null(True))
            .with_columns(segment=pl.col("brk").cast(pl.Int64).cum_sum()))
    return df.select("id", "inst", "workbookId", "school", "page", "solPage", "number", "tags", "tagset",
                     "majorUnit", "minorUnit", "answer", "has_solution", "sib_cluster", "dup_key", "dup_group",
                     "split_unit", "heldout", "cross_copy", "segment")


def check(df: pl.DataFrame) -> None:
    """Leak assertions: usable held-out items have no exact copy in training; sibling clusters never straddle.
    Items with cross_copy=True must be excluded from gold queries and from training pairs."""
    usable = df.filter(pl.col("heldout") & ~pl.col("cross_copy") & pl.col("dup_key").is_not_null())
    train_keys = df.filter(~pl.col("heldout") & pl.col("dup_key").is_not_null())["dup_key"]
    assert not usable["dup_key"].is_in(train_keys.implode()).any(), "held-out item has a copy in training"
    c = df.group_by("sib_cluster").agg(sides=pl.col("heldout").n_unique())
    assert c.filter(pl.col("sides") > 1).height == 0, "sibling cluster crosses the split"
    assert df["id"].n_unique() == df.height, "duplicate ids"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    df = build()
    check(df)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(OUT)
    n = df.height
    clustered = df.filter(pl.col("sib_cluster") != pl.col("workbookId"))
    print(f"items: {n:,} (elementary {df.filter(pl.col('school') == 'elementary').height:,}, "
          f"middle {df.filter(pl.col('school') == 'middle').height:,})")
    print(f"answer usable: {df['answer'].is_not_null().mean():.1%}; has solution page: {df['has_solution'].mean():.1%}")
    print(f"sibling clusters: {clustered['sib_cluster'].n_unique()} covering {clustered['workbookId'].n_unique()} "
          f"workbooks / {clustered.height:,} items")
    dg = df.group_by("dup_group").agg(n=pl.len()).filter(pl.col("n") > 1)
    print(f"exact-copy groups: {dg.height:,} groups, {int((dg['n'] - 1).sum()):,} redundant items")
    h = df.filter(pl.col("heldout"))
    print(f"held-out: {h.height:,} items ({h.height / n:.1%}) in {h['workbookId'].n_unique()} workbooks; "
          f"{h['cross_copy'].sum()} flagged cross-copies; leak checks passed")
    seg = df.group_by("segment").agg(n=pl.len())["n"]
    print(f"segments: {seg.len():,}; median size {int(seg.median())}; items in size>20: "
          f"{float(seg.filter(seg > 20).sum()) / n:.1%}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
