"""Eedi test bed for "find problems with the same solution principle".

Every Eedi question has a ConstructId (the skill it tests). Query = one question,
relevant = the other questions with the same ConstructId. Questions whose construct has
no other question are the "no analogs" cases, used to test the threshold rules.
ConstructName / SubjectName are labels only; they never go into the model input.

Usage (x64 ML env):
    .venv-ml/Scripts/python.exe eedi_bench.py                 # all models
    .venv-ml/Scripts/python.exe eedi_bench.py --models bm25 e5
"""

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).parent
# Env overrides let the same file run on Kaggle/Colab GPUs.
DATA = Path(os.getenv("EEDI_DATA", ROOT / "data" / "external" / "eedi" / "train.csv"))
OUT = Path(os.getenv("EEDI_OUT", ROOT / "results" / "eedi"))
CACHE = Path(os.getenv("EEDI_CACHE", ROOT / "data" / "cache" / "eedi_emb"))

QWEN_TASK = ("Instruct: Given a math problem, retrieve other math problems that are solved "
             "with the same method or concept\nQuery: ")
# name -> (HF id, query prefix, document prefix). Every problem is both a query and a
# document, so asymmetric models get sim = (q.d + d.q) / 2.
MODELS = {
    "e5": ("intfloat/multilingual-e5-base", "query: ", "query: "),
    "e5-large": ("intfloat/multilingual-e5-large", "query: ", "query: "),
    "bge-m3": ("BAAI/bge-m3", "", ""),
    "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", QWEN_TASK, ""),
    "qwen3-4b": ("Qwen/Qwen3-Embedding-4B", QWEN_TASK, ""),
}
_loaded = {}


def load() -> pl.DataFrame:
    df = pl.read_csv(DATA).unique("QuestionText", keep="first", maintain_order=True)
    correct = pl.coalesce(
        pl.when(pl.col("CorrectAnswer") == c).then(pl.col(f"Answer{c}Text")) for c in "ABCD")
    return df.with_columns(
        text_q=pl.col("QuestionText"),
        text_qa=pl.col("QuestionText") + "\nAnswer: " + correct.cast(pl.String),
    )


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z]+|\d+|\\[a-z]+|[^\s\w]", s.lower())


def bm25_sim(texts: list[str]) -> np.ndarray:
    from rank_bm25 import BM25Okapi
    bm = BM25Okapi([tokens(t) for t in texts])
    sim = np.stack([bm.get_scores(tokens(t)) for t in texts]).astype(np.float32)
    return (sim + sim.T) / 2  # symmetric, so a pair has one score


def encode(hf_id: str, prefix: str, texts: list[str]) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1("\n".join([hf_id, prefix, *texts]).encode()).hexdigest()[:10]
    path = CACHE / f"{hf_id.replace('/', '__')}_{digest}.npy"
    if path.exists():
        return np.load(path)
    import torch
    from sentence_transformers import SentenceTransformer
    if hf_id not in _loaded:
        _loaded.clear()  # keep one model in memory
        cuda = torch.cuda.is_available()
        _loaded[hf_id] = SentenceTransformer(
            hf_id, device="cuda" if cuda else "cpu",
            model_kwargs={"torch_dtype": torch.float16} if cuda else {})
    e = _loaded[hf_id].encode([prefix + t for t in texts], batch_size=16,
                              normalize_embeddings=True, show_progress_bar=True,
                              convert_to_numpy=True).astype(np.float32)
    np.save(path, e)
    return e


def emb_sim(name: str, texts: list[str]) -> np.ndarray:
    hf_id, qp, dp = MODELS[name]
    q = encode(hf_id, qp, texts)
    if qp == dp:
        return q @ q.T
    d = encode(hf_id, dp, texts)
    sim = q @ d.T
    return (sim + sim.T) / 2


def retrieval_metrics(sim: np.ndarray, groups: np.ndarray, subjects: np.ndarray) -> dict:
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    order = np.argsort(-s, axis=1)[:, :10]
    rel = groups[order] == groups[:, None]
    has = (groups[None, :] == groups[:, None]).sum(1) > 1
    rel, n_rel = rel[has], (groups[None, :] == groups[:, None]).sum(1)[has] - 1
    first = np.where(rel.any(1), rel.argmax(1) + 1, 0)
    return {
        "queries": int(has.sum()),
        "R@1": float(rel[:, 0].mean()),
        "R@5": float((rel[:, :5].sum(1) / np.minimum(n_rel, 5)).mean()),
        "Hit@5": float(rel[:, :5].any(1).mean()),
        "Hit@10": float(rel.any(1).mean()),
        "MRR@10": float(np.where(first > 0, 1 / np.maximum(first, 1), 0).mean()),
        "subject@1": float((subjects[order[has, 0]] == subjects[has]).mean()),
    }


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    from scipy.stats import rankdata
    r = rankdata(score)  # average ranks, so ties count as half
    n1, n0 = label.sum(), (~label).sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def per_query(s: np.ndarray, rel: np.ndarray, floor: float, band: float) -> dict:
    """Return set per query = candidates (never the query itself) with
    score >= max(floor, top1 - band). Per-query set F1; empty-vs-empty counts as 1."""
    thr = np.maximum(floor, s.max(1) - band)
    got = (s >= thr[:, None]) & np.isfinite(s)
    tp, n_got, n_rel = (got & rel).sum(1), got.sum(1), rel.sum(1)
    denom = n_got + n_rel
    f1 = np.where(denom == 0, 1.0, 2 * tp / np.maximum(denom, 1))
    return {"f1": f1, "tp": tp, "n_got": n_got, "n_rel": n_rel}


def summarize(q: dict) -> dict:
    ana = q["n_rel"] > 0
    answered = ana & (q["n_got"] > 0)
    return {
        "F1": float(q["f1"].mean()),
        "abstain_acc_noanalog": float((q["n_got"][~ana] == 0).mean()),
        "answered_analog": float(answered.sum() / ana.sum()),
        "P_analog": float((q["tp"][answered] / q["n_got"][answered]).mean()) if answered.any() else 0.0,
        "R_analog": float((q["tp"][ana] / q["n_rel"][ana]).mean()),
        "pairF1_micro": float(2 * q["tp"].sum() / (q["n_got"].sum() + q["n_rel"].sum())),
    }


def threshold_metrics(sim: np.ndarray, groups: np.ndarray) -> dict:
    """Tune (floor, band) on half of the constructs, apply to the other half (and swap);
    the held-out per-query results of both folds are pooled and summarized once."""
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    rel = groups[None, :] == groups[:, None]
    np.fill_diagonal(rel, False)
    has = rel.any(1)
    top1 = s.max(1)
    uniq = np.random.default_rng(0).permutation(np.unique(groups))
    fold_of = {g: i % 2 for i, g in enumerate(uniq)}  # balanced construct split
    fold = np.array([fold_of[g] for g in groups])
    lo, hi = np.quantile(top1, [0.02, 0.98])
    floors = np.r_[-np.inf, np.linspace(lo, hi, 25)]
    spread = float(np.quantile(top1, 0.9) - np.quantile(top1, 0.1)) or 1.0
    bands = np.r_[0.0, np.linspace(0.02, 1.0, 15) * spread, np.inf]
    out = {"noanalog_AUROC_top1": auroc(top1, has)}
    for rule, grid in {"floor_only": [(f, np.inf) for f in floors],
                       "band_only": [(-np.inf, b) for b in bands],
                       "floor+band": [(f, b) for f in floors for b in bands]}.items():
        pooled = {k: np.zeros(len(groups)) for k in ("f1", "tp", "n_got", "n_rel")}
        for k in (0, 1):
            tune, test = fold == k, fold != k
            # restrict candidates to the same fold so each half is a self-contained corpus
            sub = lambda m: (np.where(m[:, None] & m[None, :], s, -np.inf), rel & m[:, None] & m[None, :])
            st, rt = sub(tune)
            best = max(grid, key=lambda fb: per_query(st, rt, *fb)["f1"][tune].mean())
            se, re_ = sub(test)
            q = per_query(se, re_, *best)
            for key in pooled:
                pooled[key][test] = q[key][test]
        out[rule] = summarize(pooled)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["bm25", "e5", "bge-m3", "qwen3-0.6b"])
    ap.add_argument("--texts", nargs="+", default=["text_q", "text_qa"])
    args = ap.parse_args()

    df = load()
    groups = df["ConstructId"].to_numpy()
    subjects = df["SubjectId"].to_numpy()
    print(f"{len(df)} questions, {df['ConstructId'].n_unique()} constructs, "
          f"{int(((groups[None, :] == groups[:, None]).sum(1) == 1).sum())} without analogs")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.models:
        for tag in args.texts:
            texts = df[tag].to_list()
            t0 = time.time()
            sim = bm25_sim(texts) if name == "bm25" else emb_sim(name, texts)
            row = {"model": name, "text": tag, "sec": round(time.time() - t0, 1),
                   **retrieval_metrics(sim, groups, subjects), **threshold_metrics(sim, groups)}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
    (OUT / "results.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nmodel        text     R@1   Hit@5  MRR@10 subj@1 | noAnalogAUC  per-query F1 floor / band / both")
    for r in rows:
        print(f"{r['model']:<12} {r['text']:<8} {r['R@1']:.3f} {r['Hit@5']:.3f} {r['MRR@10']:.3f}  "
              f"{r['subject@1']:.3f} | {r['noanalog_AUROC_top1']:.3f}        "
              f"{r['floor_only']['F1']:.3f} / {r['band_only']['F1']:.3f} / {r['floor+band']['F1']:.3f}"
              f"  (abstain {r['floor+band']['abstain_acc_noanalog']:.2f}, P {r['floor+band']['P_analog']:.2f},"
              f" R {r['floor+band']['R_analog']:.2f})")


if __name__ == "__main__":
    main()
