"""Triplets for the L_txt LoRA (plan section 6 'Model', P6): anchor / positive / hard negative from TRAIN agreed labels only.

python -m pilot.pairs   -> data/pilot/triplets.parquet, results/pilot/triplets.json

Rules: anchors = train items with agree==True and method != other (labels_v3m); positive = same method, eligible (other sib_cluster,
other dup_group, not a near-copy), preferably from another workbook, else same workbook (never a dup / near-copy / self), random with
seed 0; hard negative = the highest Z_txt-cosine eligible train item with a different method whose cosine <= 0.95 x cos(anchor, positive)
(TopK-PercPos 0.95); <= 4 anchors per segment (deterministic hash order); anchors per method capped at 3 x median class count.
Texts: anchor = query instruction + problem OCR text, positive / negative = problem OCR text (query-side-only instruction, like Z_txt).
"""
import json
import sys

import numpy as np
import polars as pl

from pilot import baselines as B
from pilot import config as C
from pilot import mgate

PERC_POS = 0.95
MAX_PER_SEGMENT = 4
CAP_MULT = 3
INSTRUCTION = "Instruct: Given a math problem, retrieve problems solved with the same method\nQuery: "


def cap_per_method(anchors: list[int], method: np.ndarray, tie: np.ndarray, mult: int = CAP_MULT) -> list[int]:
    """Keep at most mult x median-class-count anchors per method (deterministic: lowest tie-hash kept)."""
    counts: dict[str, int] = {}
    for a in anchors:
        counts[method[a]] = counts.get(method[a], 0) + 1
    cap = int(mult * np.median(list(counts.values())))
    kept: dict[str, int] = {}
    out = []
    for a in sorted(anchors, key=lambda i: tie[i]):
        if kept.get(method[a], 0) < cap:
            kept[method[a]] = kept.get(method[a], 0) + 1
            out.append(a)
    return sorted(out)


def limit_per_segment(anchors: list[int], workbook: np.ndarray, segment: np.ndarray, tie: np.ndarray, k: int = MAX_PER_SEGMENT) -> list[int]:
    seen: dict[tuple, int] = {}
    out = []
    for a in sorted(anchors, key=lambda i: tie[i]):
        key = (workbook[a], segment[a])
        if seen.get(key, 0) < k:
            seen[key] = seen.get(key, 0) + 1
            out.append(a)
    return sorted(out)


def pick_negative(cos_row: np.ndarray, cand: np.ndarray, pos_cos: float, tie: np.ndarray) -> int | None:
    """Highest-cosine candidate whose cosine is <= PERC_POS x the positive's cosine (cos assumed positive-valued here)."""
    if not len(cand):
        return None
    order = cand[np.lexsort((tie[cand], -cos_row[cand]))]
    thr = PERC_POS * pos_cos
    for n in order:
        if cos_row[n] <= thr:
            return int(n)
    return None


def build(seed: int = 0) -> pl.DataFrame:
    df, D, Q = mgate.load_emb()
    ids = df["id"].to_list()
    own = mgate.own_labels()
    near, _ = B.near_copy_matrix(df["text"].to_list())
    E = B.eligibility(df, near)
    tie = B.tie_hash(df)
    cos = (Q @ D.T).astype(np.float32)
    role, wb, seg = df["role"].to_numpy(), df["workbookId"].to_numpy(), df["segment"].to_numpy()
    dup = df["dup_group"].to_numpy()
    method = np.array([own.get(i, "") for i in ids])
    train = np.flatnonzero((role == "train") & (method != ""))
    anchors = limit_per_segment(cap_per_method(list(train), method, tie), wb, seg, tie)
    rng = np.random.default_rng(seed)
    trset = np.zeros(len(ids), bool)
    trset[train] = True
    rows = []
    for a in anchors:
        same = trset & (method == method[a])
        same[a] = False
        el = np.flatnonzero(same & E[a])
        if len(el):
            other_wb = el[wb[el] != wb[a]]
            pool = other_wb if len(other_wb) else el
            kind = "other_workbook" if len(other_wb) else "same_workbook_eligible"
        else:  # fallback: same workbook, never a dup / near-copy of the anchor
            pool = np.flatnonzero(same & (wb == wb[a]) & (dup != dup[a]) & ~near[a])
            kind = "same_workbook_fallback"
        if not len(pool):
            continue
        p = int(rng.choice(np.sort(pool)))
        cand = np.flatnonzero(trset & (method != method[a]) & E[a])
        n = pick_negative(cos[a], cand, float(cos[a, p]), tie)
        if n is None:
            continue
        rows.append((ids[a], ids[p], ids[n], str(method[a]), str(method[n]), kind, str(wb[a]), float(cos[a, p]), float(cos[a, n])))
    t = pl.DataFrame(rows, orient="row", schema={"aid": pl.String, "pid": pl.String, "nid": pl.String, "method": pl.String,
                                                  "neg_method": pl.String, "pos_kind": pl.String, "workbookId": pl.String,
                                                  "cos_ap": pl.Float32, "cos_an": pl.Float32})
    text = dict(zip(ids, df["text"].to_list()))
    clean = {i: (x.strip() or " ") for i, x in text.items()}
    t = t.with_columns(pl.Series("anchor", [INSTRUCTION + clean[i] for i in t["aid"]]),
                       pl.Series("positive", [clean[i] for i in t["pid"]]),
                       pl.Series("negative", [clean[i] for i in t["nid"]]))
    return t


def audit(t: pl.DataFrame) -> dict:
    """Leakage / sanity asserts (SC7) and summary stats."""
    items = pl.read_parquet(C.ITEMS_OUT)
    role = dict(zip(items["id"], items["role"]))
    used = set(t["aid"]) | set(t["pid"]) | set(t["nid"])
    bad = [i for i in used if role[i] != "train"]
    assert not bad, f"non-train ids in triplets: {bad[:3]}"
    gold = mgate_gold()
    assert not (used & gold), "gold-candidate ids in triplets"
    assert (t["method"] != t["neg_method"]).all()
    return {"n_triplets": t.height, "n_methods": t["method"].n_unique(), "heldout_in_triplets": 0, "gold_overlap": 0,
            "per_method": dict(t["method"].value_counts().iter_rows()), "pos_kind": dict(t["pos_kind"].value_counts().iter_rows()),
            "cos_ap_mean": round(float(t["cos_ap"].mean()), 3), "cos_an_mean": round(float(t["cos_an"].mean()), 3)}


def mgate_gold() -> set[str]:
    g = json.loads(C.GOLD_CANDS.read_text(encoding="utf-8"))
    return set(g["in_unit"]) | set(g.get("probes", []))


def main() -> None:
    t = build()
    stats = audit(t)
    t.write_parquet(C.PILOT_DIR / "triplets.parquet")
    C.RES_DIR.mkdir(parents=True, exist_ok=True)
    (C.RES_DIR / "triplets.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
