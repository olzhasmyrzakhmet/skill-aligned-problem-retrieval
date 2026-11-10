"""P0: deterministic pilot selection (plan section 6). Read-only on data/processed/*.parquet."""
import hashlib
import sys

import duckdb
import polars as pl

from pilot import config as C


def _h(s: str) -> str:
    return hashlib.md5(f"{s}||{C.SEED_TAG}".encode()).hexdigest()


def workbook_stats(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    ok = "has_solution AND answer IS NOT NULL AND NOT cross_copy"
    rel = con.sql(f"""
        SELECT workbookId, any_value(inst) AS inst, any_value(sib_cluster) AS sib_cluster,
               bool_or(heldout) AS held,
               count(DISTINCT page) FILTER (WHERE {ok}) AS pages_ok,
               count(DISTINCT solPage) FILTER (WHERE {ok}) AS sol_pages_ok,
               count(*) AS n_items
        FROM read_parquet('{C.ITEMS_EM.as_posix()}')
        WHERE school = '{C.SCHOOL}' AND minorUnit = '{C.UNIT}'
        GROUP BY workbookId""")
    return pl.DataFrame(rel.fetchall(), schema=rel.columns, orient="row").with_columns(
            sol_ratio=pl.col("sol_pages_ok") / pl.col("pages_ok").clip(lower_bound=1))


def pick_workbooks(wb: pl.DataFrame, exclude: frozenset[str] = frozenset()) -> tuple[list[str], list[str]]:
    wb = wb.filter(~pl.col("workbookId").is_in(list(exclude)))
    order = ["pages_ok", "workbookId"]
    tr = (wb.filter(~pl.col("held") & (pl.col("sol_ratio") >= C.MIN_SOL_RATIO))
            .sort(order, descending=[True, False])
            .unique("sib_cluster", keep="first", maintain_order=True)
            .sort(order, descending=[True, False]))
    train, cum = [], 0
    for r in tr.iter_rows(named=True):
        if cum >= C.TRAIN_PAGE_BUDGET:
            break
        train.append(r["workbookId"])
        cum += r["pages_ok"]
    held = wb.filter(pl.col("held") & (pl.col("pages_ok") >= C.HELD_MIN_PAGES)).sort("workbookId")["workbookId"].to_list()
    return train, held


def pick_probes() -> list[str]:
    df = pl.read_parquet(C.ITEMS_EM, columns=["id", "school", "heldout", "cross_copy", "minorUnit"]).filter(
        (pl.col("school") == C.SCHOOL) & pl.col("heldout") & ~pl.col("cross_copy")
        & pl.col("minorUnit").is_not_null() & (pl.col("minorUnit") != C.UNIT))
    df = df.with_columns(h=pl.col("id").map_elements(_h, return_dtype=pl.String),
                         uh=pl.col("minorUnit").map_elements(_h, return_dtype=pl.String))
    one = df.sort("h").unique("minorUnit", keep="first", maintain_order=True)
    return one.sort("uh").head(C.N_PROBES)["id"].to_list()


def _url(inst: str, wb: str, kind: str, n: int) -> str:
    return C.BASE_URL.format(inst=inst, wb=wb, kind=kind, n=n)


def build(exclude: frozenset[str] = frozenset()) -> tuple[pl.DataFrame, pl.DataFrame]:
    wb = workbook_stats(duckdb.connect())
    train, held = pick_workbooks(wb, exclude)
    probes = pick_probes()
    items = pl.read_parquet(C.ITEMS_EM)
    bbox = pl.read_parquet(C.PROBLEMS_MATH, columns=["id", "x1", "y1", "x2", "y2"])
    sel = items.filter((pl.col("school") == C.SCHOOL) & (pl.col("minorUnit") == C.UNIT)
                       & pl.col("workbookId").is_in(train + held))
    df = pl.concat([sel, items.filter(pl.col("id").is_in(probes))]).join(bbox, on="id", how="left")
    df = df.with_columns(role=pl.when(pl.col("id").is_in(probes)).then(pl.lit("probe"))
                         .when(pl.col("heldout")).then(pl.lit("heldout")).otherwise(pl.lit("train")))
    rows = df.to_dicts()
    df = df.with_columns(
        prob_url=pl.Series([_url(r["inst"], r["workbookId"], "problem", r["page"]) for r in rows]),
        sol_urls=pl.Series([[] if r["solPage"] is None or r["role"] == "probe" else
                            [_url(r["inst"], r["workbookId"], "solution", r["solPage"] + d) for d in (0, 1)]
                            for r in rows], dtype=pl.List(pl.String)))
    pp = df.select("inst", pl.col("workbookId").alias("wb"), pl.col("page").alias("n")).unique().with_columns(
        kind=pl.lit("problem"))
    sp = (df.filter((pl.col("role") != "probe") & pl.col("solPage").is_not_null())
            .select("inst", pl.col("workbookId").alias("wb"), pl.col("solPage").alias("n")))
    sp = pl.concat([sp, sp.with_columns(n=pl.col("n") + 1)]).unique().with_columns(kind=pl.lit("solution"))
    pages = pl.concat([pp, sp]).sort("kind", "inst", "wb", "n")
    pr = pages.to_dicts()
    pages = pages.with_columns(
        url=pl.Series([_url(r["inst"], r["wb"], r["kind"], r["n"]) for r in pr]),
        local_path=pl.Series([f"data/images/{r['inst']}/{r['wb']}/{r['kind']}s/{r['n']:04d}.webp" for r in pr]))
    assert df["id"].n_unique() == df.height, "duplicate ids"
    assert not df.filter((pl.col("role") == "train") & pl.col("heldout")).height
    assert not set(train) & set(wb.filter(pl.col("held"))["workbookId"]), "train workbook is held"
    sides = df.filter(pl.col("role") != "probe").group_by("sib_cluster").agg(r=pl.col("role").n_unique())
    assert not sides.filter(pl.col("r") > 1).height, "sib_cluster has both train and heldout"
    return df, pages


def main() -> None:
    exclude = frozenset(sys.argv[1].split(",")) if len(sys.argv) > 1 and sys.argv[1] else frozenset()
    df, pages = build(exclude)
    C.PILOT_DIR.mkdir(parents=True, exist_ok=True)
    df.write_parquet(C.ITEMS_OUT)
    pages.write_parquet(C.PAGES_OUT)
    print(df.group_by("workbookId", "role").agg(n=pl.len(), pg=pl.col("page").n_unique()).sort("role", "workbookId"))
    print(pages.group_by("kind").agg(n=pl.len()))


if __name__ == "__main__":
    main()
