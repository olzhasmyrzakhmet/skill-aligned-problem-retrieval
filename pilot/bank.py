"""MVP bank: about 10,000 middle-school problems across all semesters (deviation 85). Writes data/bank/items.parquet, pages.parquet.

Whole workbooks are added in hash order until each semester reaches its proportional quota, at most one workbook per
sib_cluster majority so that analogs across workbooks exist. Two excluded item types are excluded (partner rule).
"""
import hashlib

import polars as pl

from pilot import config as C

TARGET = 10_000
SEMESTERS = ["중1-1", "중1-2", "중2-1", "중2-2", "중3-1", "중3-2"]
OUT = C.ROOT / "data" / "bank"


def h(x: str) -> str:
    return hashlib.sha256(f"bank|{x}".encode()).hexdigest()


def select() -> pl.DataFrame:
    em = pl.read_parquet(C.ROOT / "data/processed/items_em.parquet").filter((pl.col("school") == "middle") & pl.col("majorUnit").is_in(SEMESTERS) & ~pl.col("cross_copy"))
    pm = pl.read_parquet(C.ROOT / "data/processed/problems_math.parquet", columns=["id", "type", "x1", "y1", "x2", "y2", "ex1", "ey1", "ex2", "ey2"])
    d = em.join(pm, on="id", how="left").filter(~pl.col("type").is_in(["EXCLUDED_A", "EXCLUDED_B"]).fill_null(False)).filter(pl.col("x1").is_not_null())
    d = d.with_columns(pl.col("page").cast(pl.Int64))
    quota = {s: TARGET * n / d.height for s, n in d.group_by("majorUnit").len().iter_rows()}
    picked: list[pl.DataFrame] = []
    used_clusters: set = set()
    used_wb: set[str] = set()
    for s in SEMESTERS:
        part = d.filter(pl.col("majorUnit") == s)
        wbs = sorted(part["workbookId"].unique().to_list(), key=h)
        got = 0
        for w in wbs:
            if got >= quota[s]:
                break
            if w in used_wb:
                continue
            rows = part.filter(pl.col("workbookId") == w)
            cl = rows["sib_cluster"].mode().to_list()[0]
            if cl in used_clusters:
                continue
            used_clusters.add(cl)
            used_wb.add(w)
            picked.append(rows)
            got += rows.height
    return pl.concat(picked).unique("id", keep="first").sort("workbookId", "page", "number")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    b = select()
    b.write_parquet(OUT / "items.parquet")
    pages = b.select("inst", "workbookId", "page").unique().sort("workbookId", "page")
    pages.write_parquet(OUT / "pages.parquet")
    print("items", b.height, "workbooks", b["workbookId"].n_unique(), "pages", pages.height)
    print(b.group_by("majorUnit").len().sort("majorUnit").rows())
    print("types", b.group_by("type").len().sort("len", descending=True).rows()[:8])
    print("dup groups", b["dup_group"].n_unique(), "sib clusters", b["sib_cluster"].n_unique())


if __name__ == "__main__":
    main()
