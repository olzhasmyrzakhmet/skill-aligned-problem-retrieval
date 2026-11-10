"""Split the raw export into working sets without deleting anything.

data/raw/ stays untouched (it is the copy of what the company shared). This writes:
    data/processed/problems_math.parquet   problems from the math workbooks + workbook info
    data/processed/problems_other.parquet  all remaining problems (subject unknown, kept for
                                           later checks on other subjects)
Derived copies (parentProblemId set) are kept and flagged with is_derived, not removed.

Usage:
    uv run prepare.py
"""

from pathlib import Path

import duckdb

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

PROBLEMS = f"read_parquet('{(RAW / 'problems' / '*.parquet').as_posix()}')"
WORKBOOKS = f"read_parquet('{(RAW / 'workbooks' / '*.parquet').as_posix()}')"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"""
        CREATE TEMP VIEW problems AS
        SELECT p.*,
               p.parentProblemId IS NOT NULL AS is_derived,
               w.id IS NOT NULL             AS in_math_workbook,
               w.subject  AS wb_subject,
               w.grade    AS wb_grade,
               w.category AS wb_category,
               w.school   AS wb_school
        FROM {PROBLEMS} p
        LEFT JOIN {WORKBOOKS} w ON p.workbookId = w.id
    """)
    for name, cond in (("problems_math", "in_math_workbook"), ("problems_other", "NOT in_math_workbook")):
        path = (OUT / f"{name}.parquet").as_posix()
        con.execute(f"COPY (SELECT * FROM problems WHERE {cond}) TO '{path}' (FORMAT parquet)")
        total, derived, wbs = con.execute(
            f"SELECT count(*), count(*) FILTER (is_derived), count(DISTINCT workbookId) "
            f"FROM read_parquet('{path}')").fetchone()
        print(f"{name}: {total:,} problems ({total - derived:,} original, {derived:,} derived) "
              f"in {wbs:,} workbooks -> {path}")

    raw_total = con.execute(f"SELECT count(*) FROM {PROBLEMS}").fetchone()[0]
    split_total = con.execute(
        f"SELECT count(*) FROM read_parquet('{(OUT / 'problems_*.parquet').as_posix()}')").fetchone()[0]
    assert raw_total == split_total, f"split lost rows: {raw_total} != {split_total}"
    print(f"Check: {split_total:,} = {raw_total:,} raw rows, nothing lost. data/raw is unchanged.")


if __name__ == "__main__":
    main()
