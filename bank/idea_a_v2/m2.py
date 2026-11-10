"""M2 of the master plan: close new query sets before anyone looks at them. No model, no paid call. Refuses to overwrite.

python -m bank.idea_a_v2.m2     data/bank/eval19_v2_{dev,cal,final}/queries.json, results/idea_a_v2/m2_split_registry.json

Query families were never a query before. The candidate bank stays shared, so a candidate may have been a training endpoint: this tests a new query against the known bank, as the plan's 6.2 says.
Semesters follow the bank's fresh-query distribution, except that scarce semesters are not drained by dev: final is drawn first.
"""
import hashlib
import json
import random
import sys
import time

import polars as pl

from bank import idea_a as I
from bank import idea_a_bank as B
from bank.fetch import BANK
from bank.idea_a_train import RAW_DIR, families
from bank.idea_a_training import discover_exclusions
from pilot import config as C

SEED = 20261105
SIZES = {"eval19_v2_final": 150, "eval19_v2_cal": 100, "eval19_v2_dev": 100}  # final first, so that it sees the whole fresh population
REGISTRY = C.ROOT / "results" / "idea_a_v2" / "m2_split_registry.json"


def proportional(counts: dict[str, int], n: int) -> dict[str, int]:
    """Largest-remainder allocation of n over the groups, never above a group's size."""
    total = sum(counts.values())
    raw = {k: n * v / total for k, v in counts.items()}
    out = {k: min(int(raw[k]), counts[k]) for k in counts}
    for k in sorted(counts, key=lambda k: raw[k] - int(raw[k]), reverse=True):
        if sum(out.values()) >= n:
            break
        if out[k] < counts[k]:
            out[k] += 1
    return out


def draw(fresh: list[str], sem: dict[str, str], fam: dict[str, str], taken: set[str], n: int, rng: random.Random) -> list[str]:
    """One query per family, proportional to semesters, and no family already taken by another set."""
    by: dict[str, list[str]] = {}
    seen: set[str] = set()
    for q in sorted(fresh, key=lambda q: hashlib.sha256(f"{SEED}|{q}".encode()).hexdigest()):
        f = fam.get(q, q)
        if f in taken or f in seen:
            continue
        seen.add(f)
        by.setdefault(sem[q], []).append(q)
    want = proportional({s: len(v) for s, v in by.items()}, n)
    picked = [q for s, v in by.items() for q in v[:want[s]]]
    rng.shuffle(picked)
    return picked


def main() -> None:
    if any((BANK / d).exists() for d in SIZES) or REGISTRY.exists():
        sys.exit("sets exist: fixed, nothing changed")
    items = pl.read_parquet(BANK / "items.parquet")
    fam = B.text_families(families(items, sorted(RAW_DIR.glob("*.parquet"))))
    held, _ = discover_exclusions(BANK)
    status = dict(pl.read_parquet(I.TEXT_A).select("id", "status").iter_rows())
    split = json.loads((C.ROOT / "data" / "kaggle" / "idea_a_lora_in" / "split_manifest.json").read_text(encoding="utf-8"))
    labeled = set(pl.read_parquet(B.RES)["qid"].unique().to_list())
    demo = set(json.loads((I.OUT / "demo_trained" / "queries.json").read_text(encoding="utf-8")))
    seen = set(held) | labeled | demo | set(split["validation"]) | {e["qid"] for e in split["train"]}
    used = {fam.get(i, i) for i in seen}
    sem = dict(items.select("id", "majorUnit").iter_rows())
    text = dict(pl.read_parquet(I.TEXT_A).select("id", "text").iter_rows())
    fresh = [q for q in B.pool_dict() if status.get(q) != "missing" and fam.get(q, q) not in used and len(text.get(q) or "") >= I.MIN_TEXT]
    rng = random.Random(SEED)
    taken: set[str] = set()
    sets = {}
    for name, n in SIZES.items():
        qs = draw(fresh, sem, fam, taken, n, rng)
        if len(qs) != n:
            sys.exit(f"{name}: only {len(qs)} of {n}")
        taken |= {fam.get(q, q) for q in qs}
        sets[name] = qs
    fams = [{fam.get(q, q) for q in v} for v in sets.values()]
    assert not (fams[0] & fams[1] or fams[0] & fams[2] or fams[1] & fams[2])
    assert not {f for s in fams for f in s} & used
    reg = {"created": time.strftime("%Y-%m-%d %H:%M"), "seed": SEED, "fresh_population": len(fresh), "note": "Nobody has labeled or judged these queries. final stays closed until the system is frozen.", "sets": {}}
    for name, qs in sets.items():
        d = BANK / name
        d.mkdir()
        (d / "queries.json").write_text(json.dumps(qs, indent=0), encoding="utf-8")
        reg["sets"][name] = {"queries": len(qs), "families": len({fam.get(q, q) for q in qs}), "by_semester": {s: sum(sem[q] == s for q in qs) for s in I.SEMESTERS},
                             "sha256": hashlib.sha256((d / "queries.json").read_bytes()).hexdigest()}
    REGISTRY.write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(reg, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
