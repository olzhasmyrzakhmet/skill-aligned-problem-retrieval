"""Zero-shot baselines (plan P5): B_tag, BM25, Z_img, Z_txt, Z_txt06, C_co_pre, C_co (+ eligibility, near-copies).

python -m pilot.baselines pre     # near_copies, nbrs for B_tag/BM25/Z_*, C_co_pre, rerank_pairs.parquet (needs emb/ from the embed kernel)
python -m pilot.baselines final   # C_co from data/pilot/rerank_scores.json (reranker); falls back to C_co_pre if missing
python -m pilot.baselines co24    # C_co24_pre (RRF 0.6B x char-TF-IDF, no tag filter, top-24) + rerank pairs still to score
python -m pilot.baselines co24final  # C_co24 from rerank_scores.json
Neighbour files: data/pilot/nbrs_<SYS>.parquet (qid, rank, cid, score), eligible only, <= 50 rows per query.
"""
import json
import re
import sys
from functools import lru_cache

import numpy as np
import polars as pl

from pilot import config as C

NEAR_COPY_J = 0.90  # frozen (plan section 6); never retuned
DEPTH = 50
RERANK_TOP = 30
TAG_JAC_MIN = 0.5
RRF_K = 60
CO24_TOP = 24
SYSTEMS = ["B_tag", "BM25", "Z_img", "Z_txt", "Z_txt06", "C_co_pre", "C_co"]
EMB = C.PILOT_DIR / "emb"

_TOK = re.compile(r"[가-힣]+|[a-z]+|\d+|\\[a-z]+")


def tokens(s: str) -> list[str]:
    """Hangul syllable bigrams, [a-z]+, \\d+, \\\\[a-z]+ (plan section 6)."""
    out: list[str] = []
    for m in _TOK.findall((s or "").lower()):
        if "가" <= m[0] <= "힣":
            out += [m] if len(m) == 1 else [m[i:i + 2] for i in range(len(m) - 1)]
        else:
            out.append(m)
    return out


@lru_cache(maxsize=1)
def load() -> pl.DataFrame:
    it = pl.read_parquet(C.ITEMS_OUT)
    ocr = pl.read_parquet(C.PILOT_DIR / "ocr_prob.parquet").select("id", "text")
    return it.join(ocr, on="id", how="left").with_columns(pl.col("text").fill_null(""))


def near_copy_matrix(texts: list[str]) -> np.ndarray:
    """Bool NxN: char-5-gram Jaccard of whitespace-stripped text >= NEAR_COPY_J (diagonal False)."""
    from sklearn.feature_extraction.text import CountVectorizer
    t = ["".join(x.split()) for x in texts]
    X = CountVectorizer(analyzer="char", ngram_range=(5, 5), binary=True, lowercase=False).fit_transform(t).astype(np.float32)
    inter = (X @ X.T).toarray()
    n = np.asarray(X.sum(1)).ravel()
    union = n[:, None] + n[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        j = np.where(union > 0, inter / union, 0.0)
    np.fill_diagonal(j, 0.0)
    return j >= NEAR_COPY_J, j


def eligibility(df: pl.DataFrame, near: np.ndarray) -> np.ndarray:
    """E[q, c]: c != q, other sib_cluster, other dup_group, not a text near-copy (plan section 6)."""
    sib, dup = df["sib_cluster"].to_numpy(), df["dup_group"].to_numpy()
    e = (sib[:, None] != sib[None, :]) & (dup[:, None] != dup[None, :]) & ~near
    np.fill_diagonal(e, False)
    return e


def tie_hash(df: pl.DataFrame) -> np.ndarray:
    return df["id"].hash(7).to_numpy().astype(np.uint64)


def tag_jaccard(df: pl.DataFrame) -> np.ndarray:
    tags = [set(t or []) for t in df["tags"].to_list()]
    vocab = {t: i for i, t in enumerate(sorted({x for s in tags for x in s}))}
    M = np.zeros((len(tags), len(vocab)), np.float32)
    for i, s in enumerate(tags):
        for t in s:
            M[i, vocab[t]] = 1
    inter = M @ M.T
    n = M.sum(1)
    union = n[:, None] + n[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def top_idx(score_row: np.ndarray, tie: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k best finite scores, ties broken by the fixed hash (reproducible)."""
    fin = np.flatnonzero(np.isfinite(score_row))
    order = np.lexsort((tie[fin], -score_row[fin]))
    return fin[order][:k]


def to_nbrs(S: np.ndarray, ids: list[str], tie: np.ndarray, qrows: np.ndarray, k: int = DEPTH,
            report: np.ndarray | None = None) -> pl.DataFrame:
    """Rank by S; the reported score column comes from `report` (default S), e.g. tag Jaccard for B_tag."""
    R = S if report is None else report
    rows = []
    for q in qrows:
        for r, c in enumerate(top_idx(S[q], tie, k), 1):
            rows.append((ids[q], r, ids[c], float(R[q, c])))
    return pl.DataFrame(rows, schema={"qid": pl.String, "rank": pl.Int32, "cid": pl.String, "score": pl.Float32},
                        orient="row")


def mask(S: np.ndarray, E: np.ndarray) -> np.ndarray:
    return np.where(E, S, -np.inf).astype(np.float32)


def _align_img(ids: list[str]) -> np.ndarray | None:
    p = EMB / "Z_img.npy"
    if not p.exists():
        return None
    Z = np.load(p)
    img_ids = (EMB / "ids_img.txt").read_text(encoding="utf-8").split("\n")
    pos = {i: k for k, i in enumerate(img_ids)}
    out = np.zeros((len(ids), Z.shape[1]), np.float32)
    have = np.zeros(len(ids), bool)
    for r, i in enumerate(ids):
        if i in pos:
            out[r], have[r] = Z[pos[i]], True
    return out, have


def raw_scores(df: pl.DataFrame) -> dict[str, np.ndarray]:
    """Unmasked NxN score matrices (row = query, col = candidate) for B_tag-composite, BM25, Z_*."""
    from rank_bm25 import BM25Okapi
    ids = df["id"].to_list()
    out: dict[str, np.ndarray] = {}
    jac = tag_jaccard(df)
    major, minor = df["majorUnit"].to_numpy(), df["minorUnit"].to_numpy()
    same_major = (major[:, None] == major[None, :]).astype(np.float32)
    same_minor = (minor[:, None] == minor[None, :]).astype(np.float32)
    # lexicographic (same_major, jaccard, same_minor) as one number; jaccard in [0,1] -> 100*, minor in {0,1}
    out["B_tag"] = 1000 * same_major + 10 * jac + same_minor
    out["_jac"] = jac
    docs = [tokens(t) for t in df["text"].to_list()]
    bm = BM25Okapi([d if d else ["∅"] for d in docs])
    out["BM25"] = np.stack([bm.get_scores(d if d else ["∅"]) for d in docs]).astype(np.float32)
    for name in ("Z_txt", "Z_txt06"):
        if (EMB / f"{name}.npy").exists():
            D, Q = np.load(EMB / f"{name}.npy"), np.load(EMB / f"{name}.q.npy")
            out[name] = (Q @ D.T).astype(np.float32)
    img = _align_img(ids)
    if img is not None:
        Z, have = img
        S = Z @ Z.T
        S[~have, :] = -np.inf
        S[:, ~have] = -np.inf
        out["Z_img"] = S.astype(np.float32)
    return out


def rank_in(scores: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """1-based ranks (ties by hash) of a 1-D array of scores."""
    order = np.lexsort((tie, -scores))
    r = np.empty(len(scores), np.int64)
    r[order] = np.arange(1, len(scores) + 1)
    return r


def c_co_pre(df: pl.DataFrame, raw: dict[str, np.ndarray], E: np.ndarray, tie: np.ndarray, qrows: np.ndarray):
    """Hybrid-style pre-rerank (assumption A3): tag-Jaccard>=0.5 candidates (else top-50 by Jaccard) -> RRF(BM25, Z_txt)."""
    jac, bm, zt = raw["_jac"], raw["BM25"], raw["Z_txt"]
    S = np.full(E.shape, -np.inf, np.float32)
    for q in qrows:
        el = np.flatnonzero(E[q])
        cand = el[jac[q, el] >= TAG_JAC_MIN]
        if len(cand) < DEPTH:
            cand = el[np.lexsort((tie[el], -jac[q, el]))][:DEPTH]
        rb, rz = rank_in(bm[q, cand], tie[cand]), rank_in(zt[q, cand], tie[cand])
        S[q, cand] = 1.0 / (RRF_K + rb) + 1.0 / (RRF_K + rz)
    return S


def rrf_fuse(rank_lists: list[np.ndarray], k: int = RRF_K) -> np.ndarray:
    """Reciprocal-rank fusion of several 1-based rank vectors over the same candidates: sum 1/(k+rank)."""
    return sum(1.0 / (k + r) for r in rank_lists)


def c_co24_pre(df: pl.DataFrame, raw: dict[str, np.ndarray], E: np.ndarray, tie: np.ndarray, qrows: np.ndarray) -> np.ndarray:
    """Hybrid baseline, candidate stage: Qwen3-Emb-0.6B cosine and char_wb(2-4) TF-IDF cosine on the
    problem OCR text, each ranked over the whole eligible pool (NO tag filter), fused by RRF(k=60). Top-24 are reranked."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit_transform(df["text"].to_list())
    z = raw["Z_txt06"]
    S = np.full(E.shape, -np.inf, np.float32)
    for q in qrows:
        el = np.flatnonzero(E[q])
        tf = (X[q] @ X[el].T).toarray().ravel()
        S[q, el] = rrf_fuse([rank_in(z[q, el], tie[el]), rank_in(tf, tie[el])])
    return S


def build_co24() -> dict:
    df = load()
    ids = df["id"].to_list()
    tie = tie_hash(df)
    near, _ = near_copy_matrix(df["text"].to_list())
    E = eligibility(df, near)
    raw = raw_scores(df)
    hq = np.flatnonzero((df["role"] != "train").to_numpy())
    S = c_co24_pre(df, raw, E, tie, hq)
    to_nbrs(S, ids, tie, hq, k=CO24_TOP).write_parquet(C.PILOT_DIR / "nbrs_C_co24_pre.parquet")
    pairs = {(ids[q], ids[c]) for q in hq for c in top_idx(S[q], tie, CO24_TOP)}
    have = set()
    p = C.PILOT_DIR / "rerank_scores.json"
    if p.exists():
        have = {tuple(k.split("|")) for k in json.loads(p.read_text(encoding="utf-8"))}
    todo = sorted(pairs - have)
    pl.DataFrame(todo, schema={"qid": pl.String, "cid": pl.String}, orient="row").write_parquet(
        C.PILOT_DIR / "rerank_pairs_co24_todo.parquet")
    return {"queries": int(len(hq)), "pairs_total": len(pairs), "already_scored": len(pairs & have), "todo": len(todo)}


def build_co24_final() -> dict:
    """C_co24 = C_co24_pre top-24 re-ordered by reranker probability (ties: pre-rank)."""
    pre = pl.read_parquet(C.PILOT_DIR / "nbrs_C_co24_pre.parquet")
    rs = json.loads((C.PILOT_DIR / "rerank_scores.json").read_text(encoding="utf-8"))
    rows = []
    for qid, g in pre.group_by("qid", maintain_order=True):
        qid = qid[0]
        sc = np.array([rs[f"{qid}|{c}"] for c in g["cid"]], np.float64)
        for r, k in enumerate(np.lexsort((g["rank"].to_numpy(), -sc)), 1):
            rows.append((qid, r, g["cid"][int(k)], float(sc[k])))
    pl.DataFrame(rows, schema={"qid": pl.String, "rank": pl.Int32, "cid": pl.String, "score": pl.Float32},
                 orient="row").write_parquet(C.PILOT_DIR / "nbrs_C_co24.parquet")
    return {"rows": len(rows)}


def build_pre() -> dict:
    df = load()
    ids = df["id"].to_list()
    N = len(ids)
    tie = tie_hash(df)
    near, jmat = near_copy_matrix(df["text"].to_list())
    ii, jj = np.nonzero(np.triu(near))
    pl.DataFrame({"a": [ids[i] for i in ii], "b": [ids[j] for j in jj], "jaccard": jmat[ii, jj].astype(np.float32)},
                 schema={"a": pl.String, "b": pl.String, "jaccard": pl.Float32}
                 ).write_parquet(C.PILOT_DIR / "near_copies.parquet")
    E = eligibility(df, near)
    raw = raw_scores(df)
    allq = np.arange(N)
    stats = {"n_near_copy_pairs": int(len(ii)), "eligible_per_query_mean": float(E.sum(1).mean())}
    for name in ("B_tag", "BM25", "Z_img", "Z_txt", "Z_txt06"):
        if name not in raw:
            stats[name] = "MISSING (embedding not available)"
            continue
        to_nbrs(mask(raw[name], E), ids, tie, allq, report=raw["_jac"] if name == "B_tag" else None
                ).write_parquet(C.PILOT_DIR / f"nbrs_{name}.parquet")
    hq = np.flatnonzero((df["role"] != "train").to_numpy())
    S = c_co_pre(df, raw, E, tie, hq)
    to_nbrs(S, ids, tie, hq).write_parquet(C.PILOT_DIR / f"nbrs_C_co_pre.parquet")
    pairs = []
    for q in hq:
        pairs += [(ids[q], ids[c]) for c in top_idx(S[q], tie, RERANK_TOP)]
    pl.DataFrame(pairs, schema={"qid": pl.String, "cid": pl.String}, orient="row").write_parquet(
        C.PILOT_DIR / "rerank_pairs.parquet")
    stats["rerank_pairs"] = len(pairs)
    stats["cco_queries"] = int(len(hq))
    return stats


def build_final() -> dict:
    df = load()
    ids = df["id"].to_list()
    pos = {i: k for k, i in enumerate(ids)}
    tie = tie_hash(df)
    pre = pl.read_parquet(C.PILOT_DIR / "nbrs_C_co_pre.parquet")
    p = C.PILOT_DIR / "rerank_scores.json"
    if not p.exists():
        pre.write_parquet(C.PILOT_DIR / "nbrs_C_co.parquet")
        return {"rerank": False}
    rs = json.loads(p.read_text(encoding="utf-8"))
    rows = []
    for qid, g in pre.group_by("qid", maintain_order=True):
        qid = qid[0]
        top = g.filter(pl.col("rank") <= RERANK_TOP)
        sc = np.array([rs[f"{qid}|{c}"] for c in top["cid"]], np.float64)
        order = np.lexsort((top["rank"].to_numpy(), -sc))
        for r, k in enumerate(order, 1):
            rows.append((qid, r, top["cid"][int(k)], float(sc[k])))
    pl.DataFrame(rows, schema={"qid": pl.String, "rank": pl.Int32, "cid": pl.String, "score": pl.Float32},
                 orient="row").write_parquet(C.PILOT_DIR / "nbrs_C_co.parquet")
    return {"rerank": True, "rows": len(rows)}


def system_lists(name: str) -> dict[str, list[tuple[str, float]]]:
    """qid -> ordered [(cid, score)] for the neighbour file, used by eval/pooling for depth <= 50."""
    d = pl.read_parquet(C.PILOT_DIR / f"nbrs_{name}.parquet").sort(["qid", "rank"])
    out: dict[str, list[tuple[str, float]]] = {}
    for q, c, s in zip(d["qid"], d["cid"], d["score"]):
        out.setdefault(q, []).append((c, s))
    return out


def full_lists(df: pl.DataFrame | None = None) -> dict[str, np.ndarray]:
    """Full masked score matrices (eligible-only) per system, for method-P@5 over the whole eligible pool."""
    df = load() if df is None else df
    near, _ = near_copy_matrix(df["text"].to_list())
    E = eligibility(df, near)
    raw = raw_scores(df)
    return {k: mask(v, E) for k, v in raw.items() if not k.startswith("_")}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    print(json.dumps({"pre": build_pre, "final": build_final, "co24": build_co24, "co24final": build_co24_final}[cmd](), indent=1))
