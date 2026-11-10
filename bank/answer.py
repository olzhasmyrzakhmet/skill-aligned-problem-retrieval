"""What the user sees for one query, and a latency benchmark of that lookup.

python -m bank.answer [--path data/bank/rerank.parquet] [--synthetic N]

display(): candidates with grade >= 2 and template 0 first (by new_rank), then the candidates labelled same-template.
no_analog is True when no candidate at all has grade >= 2 (rerank_final.parquet: when the similar list is empty).
"""
import argparse
import random
import statistics
import time
from pathlib import Path

import polars as pl

from bank.fetch import BANK

Row = dict  # keys: qid, idea, cid, z_rank, grade, template, new_rank


def build_index(df: pl.DataFrame) -> dict[str, list[Row]]:
    """qid -> its rows sorted by new_rank."""
    idx: dict[str, list[Row]] = {}
    for r in df.sort("qid", "new_rank").iter_rows(named=True):
        idx.setdefault(r["qid"], []).append(r)
    return idx


def display(rows: list[Row], d1_only: bool = False) -> dict:
    """{'idea', 'similar': [{cid, grade}], 'same_template': [{cid, grade}], 'no_analog': bool}

    d1_only (deviation 98): ignore the `weak` column (D2); only the template flag (Haiku or grade-3 T2) removes results. Order is then
    template last, grade descending, z_rank, as the frozen pipeline ordered it before adding D2."""
    rows = sorted(rows, key=lambda r: r["new_rank"])
    if d1_only:
        rows = sorted(({**r, "weak": 0} for r in rows), key=lambda r: (r["template"], -r["grade"], r["z_rank"]))
    pick = lambda r: {"cid": r["cid"], "grade": r["grade"]}
    similar = [pick(r) for r in rows if r["grade"] >= 2 and not r["template"] and not r.get("weak")]
    # rerank_final.parquet carries a `weak` column (precision fix): there no_analog means "nothing left to show"; otherwise the original definition
    strict = any("weak" in r for r in rows)
    return {
        "idea": rows[0]["idea"] if rows else "",
        "similar": similar,
        "same_template": [pick(r) for r in rows if r["template"]],
        "no_analog": (not similar) if strict else not any(r["grade"] >= 2 for r in rows),
    }


def lookup(idx: dict[str, list[Row]], qid: str, d1_only: bool = False) -> dict:
    return display(idx.get(qid, []), d1_only)


def percentile(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, round(p / 100 * (len(s) - 1))))]


def latency_ms(idx: dict[str, list[Row]], d1_only: bool = False) -> list[float]:
    out = []
    for q in idx:
        t = time.perf_counter()
        lookup(idx, q, d1_only)
        out.append((time.perf_counter() - t) * 1e3)
    return out


def synthetic(n: int, k: int = 20, seed: int = 0) -> pl.DataFrame:
    rng = random.Random(seed)
    rows = []
    for q in range(n):
        for j in range(k):
            rows.append({"qid": f"q{q}", "idea": "x", "cid": f"c{rng.randrange(n)}", "z_rank": j + 1,
                         "grade": rng.randrange(4), "template": int(rng.random() < 0.1), "new_rank": j + 1})
    return pl.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", type=Path, default=BANK / "rerank.parquet")
    ap.add_argument("--synthetic", type=int, help="time on N synthetic queries x 20 candidates instead of the parquet")
    ap.add_argument("--d1-only", action="store_true", help="deviation 98: ignore the `weak` column")
    a = ap.parse_args()
    df = synthetic(a.synthetic) if a.synthetic else pl.read_parquet(a.path)
    t = time.perf_counter()
    idx = build_index(df)
    print(f"index of {len(idx)} queries built in {(time.perf_counter() - t) * 1e3:.0f} ms (one-off)")
    ms = latency_ms(idx, a.d1_only)
    print(f"lookup over {len(ms)} queries: p50 {statistics.median(ms):.4f} ms, p99 {percentile(ms, 99):.4f} ms (target < 100 ms)")


if __name__ == "__main__":
    main()
