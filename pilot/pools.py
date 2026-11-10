"""Gold pool (plan P7, prereg v2 decision 2): union of the depth-5 lists of the pooled systems, deduplicated, blind-shuffled.

python -m pilot.pools            # refuses to run unless data/pilot/nbrs_L_txt.parquet exists (L* fixed first)

Writes data/pilot/tasks_gold.parquet (qid, cid, order: NO system info), data/pilot/pool_key.parquet (qid, cid, systems)
and results/pilot/pool_meta.json (sha256 of every nbrs file used, counts, judgments planned). One pool, mixed batches:
the order is a global seeded hash of (qid, cid), so batches mix queries and a rerun gives the identical file.
"""
import hashlib
import json
import sys
from pathlib import Path

import polars as pl

from pilot import config as C

SYSTEMS = ["B_tag", "C_co", "C_co24", "Z_img", "Z_txt", "L_txt", "M_gate", "F_sol"]
DEPTH = 5
SEED = "pool-v2-seed0"
TASKS_GOLD = C.PILOT_DIR / "tasks_gold.parquet"
POOL_KEY = C.PILOT_DIR / "pool_key.parquet"
POOL_META = C.RES_DIR / "pool_meta.json"
SEC_PER_JUDGMENT = 30


def nbrs_path(system: str) -> Path:
    return C.PILOT_DIR / f"nbrs_{system}.parquet"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_key(seed: str, qid: str, cid: str) -> str:
    return hashlib.sha256(f"{seed}|{qid}|{cid}".encode("utf-8")).hexdigest()


def build_pool(nbrs: dict[str, pl.DataFrame], qids: list[str], depth: int = DEPTH, seed: str = SEED) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(tasks, key). tasks = (qid, cid, order) shuffled by seeded hash with no system information; key = (qid, cid, systems).

    A candidate retrieved by several systems appears once. A query's own id never enters its pool. A system with no
    row for a query is an error (silent holes would bias the pool), a list shorter than `depth` is allowed.
    """
    seen: dict[tuple[str, str], set[str]] = {}
    for system, df in nbrs.items():
        have = set(df["qid"].unique().to_list())
        missing = [q for q in qids if q not in have]
        if missing:
            raise ValueError(f"system {system}: no neighbours for {len(missing)} gold queries, e.g. {missing[0]}")
        top = df.filter(pl.col("qid").is_in(qids) & (pl.col("rank") <= depth) & (pl.col("cid") != pl.col("qid")))
        for q, c in zip(top["qid"], top["cid"]):
            seen.setdefault((q, c), set()).add(system)
    rows = sorted(seen, key=lambda qc: _hash_key(seed, *qc))
    tasks = pl.DataFrame({"qid": [q for q, _ in rows], "cid": [c for _, c in rows], "order": list(range(len(rows)))},
                         schema={"qid": pl.String, "cid": pl.String, "order": pl.Int64})
    key = pl.DataFrame({"qid": [q for q, _ in rows], "cid": [c for _, c in rows], "systems": [sorted(seen[qc]) for qc in rows]},
                       schema={"qid": pl.String, "cid": pl.String, "systems": pl.List(pl.String)})
    return tasks, key


def gold_qids(cands: dict, n_spares: int = 0) -> list[str]:
    """primary in-unit queries + out-of-unit probes (+ the first n_spares spares in file order, for logged replacements)."""
    spares = [q for q in cands["in_unit"] if q not in set(cands["primary_36"])]
    return list(cands["primary_36"]) + list(cands["probes"]) + spares[:n_spares]


def main(n_spares: int = 0) -> None:
    lt = nbrs_path("L_txt")
    if not lt.exists():
        raise SystemExit(f"REFUSED: {lt} missing. The pool is built only after L* neighbours exist (prereg decision 5).")
    if TASKS_GOLD.exists():
        raise SystemExit(f"REFUSED: {TASKS_GOLD} exists; one pool, no reruns after pooling.")
    cands = json.loads(C.GOLD_CANDS.read_text(encoding="utf-8"))
    qids = gold_qids(cands, n_spares)
    nbrs = {s: pl.read_parquet(nbrs_path(s)) for s in SYSTEMS}
    tasks, key = build_pool(nbrs, qids)
    tasks.write_parquet(TASKS_GOLD)
    key.write_parquet(POOL_KEY)
    per_q = tasks.group_by("qid").len()["len"]
    meta = {"seed": SEED, "depth": DEPTH, "systems": SYSTEMS, "n_queries": len(qids), "n_spares_included": n_spares,
            "judgments_planned": tasks.height, "hours_at_30s": round(tasks.height * SEC_PER_JUDGMENT / 3600, 2),
            "pool_per_query_mean": float(per_q.mean()), "pool_per_query_max": int(per_q.max()),
            "nbrs_sha256": {s: sha256_file(nbrs_path(s)) for s in SYSTEMS}, "nbrs_L_txt_sha256": sha256_file(lt),
            "tasks_gold_sha256": sha256_file(TASKS_GOLD)}
    POOL_META.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "nbrs_sha256"}))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
