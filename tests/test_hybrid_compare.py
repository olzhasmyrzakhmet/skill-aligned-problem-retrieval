import numpy as np
import polars as pl
import pytest

from bank import hybrid_compare as cc
from bank import eval as E
from bank import neighbours as nb
from pilot import baselines as pb


def _toy(n=40, seed=0):
    rng = np.random.default_rng(seed)
    words = ["이차방정식", "근의공식", "삼각형", "넓이", "연립방정식", "함수", "그래프", "확률", "평행선", "각도"]
    texts = [" ".join(rng.choice(words, 6)) + f" {k}번 문제 값을 구하시오" for k in range(n)]
    df = pl.DataFrame({"id": [f"id{k}" for k in range(n)], "text": texts, "sib_cluster": list(range(n)), "dup_group": list(range(n))})
    D = rng.normal(size=(n, 8)).astype(np.float32)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    Q = (D + 0.3 * rng.normal(size=D.shape)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return df, D, Q


def test_co24_candidates_match_the_pilot_function():
    """Same ranking as pilot.baselines.c_co24_pre (the code the pilot's C_co24 used) on every query of a toy bank."""
    df, D, Q = _toy()
    texts = df["text"].to_list()
    tie = pb.tie_hash(df)
    near, _ = pb.near_copy_matrix(texts)
    E_ = pb.eligibility(df, near)
    raw = {"Z_txt06": (Q @ D.T).astype(np.float32)}
    S = pb.c_co24_pre(df, raw, E_, tie, np.arange(len(df)))
    X = cc.tfidf_matrix(texts)
    for q in range(len(df)):
        el = np.flatnonzero(E_[q])
        mine = cc.co24_candidates(raw["Z_txt06"][q, el], (X[q] @ X[el].T).toarray().ravel(), el, tie, 24)
        assert mine == [int(i) for i in pb.top_idx(S[q], tie, 24)]
        assert q not in mine and len(mine) == 24


def test_tfidf_is_char_wb_2_4():
    X = cc.tfidf_matrix(["ab cd", "cd ef"])
    assert X.shape[0] == 2 and abs(X[0].multiply(X[0]).sum() - 1) < 1e-6  # l2-normalised, so dot = cosine


def test_eligible_row_applies_cluster_dup_nearcopy_and_text_length():
    texts = ["이차방정식의 해를 구하시오 가나다라마바사", "이차방정식의 해를 구하시오 가나다라마바사", "전혀 다른 문제입니다 삼각형의 넓이를 구하시오",
             "짧음", "또 다른 문제 연립방정식을 푸시오 abcdefg"]
    sib = np.array([0, 1, 2, 3, 0])
    dup = np.array([0, 1, 2, 3, 4])
    X = nb.ngram_matrix(texts)
    ng = np.asarray(X.sum(1)).ravel()
    usable = np.array([len(t) >= 20 for t in texts])
    assert not usable[3]
    e = cc.eligible_row(0, X, ng, sib, dup, usable)
    assert not e[0]       # itself
    assert not e[1]       # text near-copy (Jaccard >= 0.9)
    assert e[2]           # ordinary candidate
    assert not e[3]       # text under 20 chars
    assert not e[4]       # same sib_cluster


def test_rerank_order_prob_desc_ties_by_prerank():
    assert cc.rerank_order(["a", "b", "c", "d"], [0.1, 0.9, 0.9, 0.5]) == ["b", "c", "d", "a"]
    assert cc.rerank_order(["a", "b"], [0.5, 0.5]) == ["a", "b"]


def test_pick_queries_excludes_earlier_sets_and_is_even():
    sem = {f"i{k}": E.SEMESTERS[k % 6] for k in range(900)}
    old = set(E.choose_queries(sem, set(sem))) | set(E.choose_queries(sem, set(sem), 40, "bank-eval2"))
    q = cc.pick_queries(sem, set(sem), old)
    assert len(q) == 40 and not set(q) & old and q == cc.pick_queries(sem, set(sem), old)
    assert sorted(sum(sem[x] == s for x in q) for s in E.SEMESTERS) == [6, 6, 7, 7, 7, 7]
    assert q != E.choose_queries(sem, set(sem) - old)  # prefix differs: not the bank-eval choice


@pytest.mark.parametrize("delta,lo,holds", [(0.05, 0.001, True), (0.0499, 0.1, False), (0.2, 0.0, False), (0.2, -0.01, False), (0.06, 0.02, True)])
def test_rule_edges(delta, lo, holds):
    assert cc.rule_holds(delta, lo) is holds


def test_wins_counts_ties_and_losses():
    assert cc.wins({"a": 1.0, "b": 0.5, "c": 0.2}, {"a": 0.5, "b": 0.5, "c": 0.9}) == {"wins": 1, "ties": 1, "losses": 1, "n": 3}


def test_candidate_hit_and_pool_sizes():
    r = cc.candidate_hit({"q1": {"a", "b"}, "q2": {"c"}, "q3": set()}, {"q1": ["a", "x"], "q2": []})
    assert r["pooled"] == pytest.approx(1 / 3) and r["per_query_mean"] == pytest.approx(0.25) and r["queries"] == 2
    ps = cc.pool_sizes([("p1", "q1", "a"), ("p2", "q1", "b"), ("p3", "q2", "c")])
    assert ps == {"pairs": 3, "mean": 1.5, "min": 1, "max": 2, "median": 1.5}


def test_configure_points_judging_at_eval3_and_cap():
    old = (E.EVAL, E.USAGE, E.CAP_USD)
    try:
        cc.configure()
        assert E.EVAL == cc.EVAL3 and E.USAGE == cc.EVAL3 / "usage.jsonl" and E.CAP_USD == cc.CAP_USD <= 6.0
    finally:
        E.EVAL, E.USAGE, E.CAP_USD = old
