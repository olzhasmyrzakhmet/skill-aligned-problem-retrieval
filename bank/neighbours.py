"""Top-50 eligible neighbours per bank item from Z_txt -> data/bank/nbrs_Z_txt.parquet (qid, rank, cid, score).

Eligibility (pilot rule): c != q, different sib_cluster, different dup_group, char-5-gram Jaccard of whitespace-stripped
OCR text < 0.90. Score = Z_txt.q[q] . Z_txt[c] (query embedding with instruction vs document embedding), as in the pilot.

python -m bank.neighbours
"""
import numpy as np
import polars as pl

from bank.kjob_bank import BANK

NEAR_COPY_J = 0.90
K = 50
CHUNK = 512


def ngram_matrix(texts: list[str]):
    from sklearn.feature_extraction.text import CountVectorizer
    t = ["".join(x.split()) for x in texts]
    return CountVectorizer(analyzer="char", ngram_range=(5, 5), binary=True, lowercase=False).fit_transform(t).astype(np.float32).tocsr()


def eligible_block(rows: slice, X, n_gram: np.ndarray, sib: np.ndarray, dup: np.ndarray) -> np.ndarray:
    """Bool [len(rows), N]: eligibility of every candidate for the query rows."""
    inter = (X[rows] @ X.T).toarray()
    union = n_gram[rows, None] + n_gram[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        jac = np.where(union > 0, inter / union, 0.0)
    e = (sib[rows, None] != sib[None, :]) & (dup[rows, None] != dup[None, :]) & (jac < NEAR_COPY_J)
    e[np.arange(e.shape[0]), np.arange(rows.start, rows.start + e.shape[0])] = False
    return e


def main() -> None:
    emb = BANK / "emb"
    ids = (emb / "ids.txt").read_text(encoding="utf-8").split("\n")
    D, Q = np.load(emb / "Z_txt.npy"), np.load(emb / "Z_txt.q.npy")
    items = pl.read_parquet(BANK / "items.parquet")
    ocr = pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text")
    df = pl.DataFrame({"id": ids}).join(items.select("id", "sib_cluster", "dup_group"), on="id", how="left").join(
        ocr, on="id", how="left").with_columns(pl.col("text").fill_null(""))
    assert df.height == len(ids) == D.shape[0] == Q.shape[0], "row mismatch between ids, embeddings and items"
    sib, dup = df["sib_cluster"].to_numpy(), df["dup_group"].to_numpy()
    X = ngram_matrix(df["text"].to_list())
    n_gram = np.asarray(X.sum(1)).ravel()
    qs, rk, cs, sc = [], [], [], []
    for a in range(0, len(ids), CHUNK):
        rows = slice(a, min(a + CHUNK, len(ids)))
        s = Q[rows] @ D.T
        s[~eligible_block(rows, X, n_gram, sib, dup)] = -np.inf
        top = np.argpartition(-s, K, axis=1)[:, :K]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(s, top, 1), axis=1), 1)
        for r in range(top.shape[0]):
            for j, c in enumerate(top[r]):
                if np.isfinite(s[r, c]):
                    qs.append(ids[a + r]); rk.append(j + 1); cs.append(ids[c]); sc.append(float(s[r, c]))
        print(a, len(ids), flush=True)
    pl.DataFrame({"qid": qs, "rank": rk, "cid": cs, "score": sc}, schema={
        "qid": pl.String, "rank": pl.Int32, "cid": pl.String, "score": pl.Float32}).write_parquet(BANK / "nbrs_Z_txt.parquet")
    print("wrote nbrs_Z_txt.parquet rows", len(qs))


if __name__ == "__main__":
    main()
