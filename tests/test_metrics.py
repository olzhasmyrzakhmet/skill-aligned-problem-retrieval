import numpy as np
import pytest

from pilot import baselines as B
from pilot import metrics as M


def test_p_at_k_short_list_counts_missing_as_zero():
    assert M.p_at_k([2, 0, 3], 5) == pytest.approx(2 / 5)
    assert M.p_at_k([0, 0, 0, 0, 0], 5) == 0.0


def test_ndcg_perfect_and_worst():
    assert M.ndcg_at_k([1, 1, 0, 0, 0], 5) == pytest.approx(1.0)
    assert M.ndcg_at_k([0, 0, 0, 0, 0], 5) == 0.0


def test_ndcg_hand_computed():
    # relevant at ranks 2 and 4, pool has 3 relevant: dcg = 1/log2(3) + 1/log2(5); ideal = 1 + 1/log2(3) + 1/2
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    ideal = 1 + 1 / np.log2(3) + 0.5
    assert M.ndcg_at_k([0, 1, 0, 1, 0], 5, n_relevant=3) == pytest.approx(dcg / ideal)


def test_ndcg_no_relevant_in_pool_is_zero_not_nan():
    assert M.ndcg_at_k([0, 0, 0], 5, n_relevant=0) == 0.0


def test_judged_at_k():
    assert M.judged_at_k(["a", "b", "c"], {"a", "c"}, 3) == pytest.approx(2 / 3)
    assert M.judged_at_k([], set(), 5) == 1.0


def test_method_p5_skips_unlabelled():
    mo = {"b": "x", "d": "y", "e": "x"}
    # a, c unlabelled -> condensed list b, d, e ; query method x -> 2/3
    s, n = M.method_p_at_5(["a", "b", "c", "d", "e"], mo, "x")
    assert (s, n) == (pytest.approx(2 / 3), 3)


def test_method_p5_no_labelled_candidates():
    assert M.method_p_at_5(["a"], {}, "x") == (0.0, 0)


def test_method_p5_only_top5_labelled():
    mo = {c: "x" if i < 2 else "y" for i, c in enumerate("abcdefg")}
    s, n = M.method_p_at_5(list("abcdefg"), mo, "x")
    assert (s, n) == (pytest.approx(2 / 5), 5)


def test_bootstrap_detects_shift_and_is_seeded():
    a = np.linspace(0.5, 1.0, 40)
    b = a - 0.2
    r1, r2 = M.paired_bootstrap(a, b, n=2000), M.paired_bootstrap(a, b, n=2000)
    assert r1 == r2
    assert r1["delta"] == pytest.approx(0.2) and r1["ci_lo"] > 0.19 and r1["p_gt0"] == 1.0


def test_bootstrap_no_difference():
    rng = np.random.default_rng(1)
    x = rng.random(50)
    r = M.paired_bootstrap(x, x)
    assert r["delta"] == 0.0 and r["ci_lo"] == 0.0 and r["p_gt0"] == 0.0


def test_tokens_bigrams_and_latex():
    assert B.tokens("이차방정식 x^2=3") == ["이차", "차방", "방정", "정식", "x", "2", "3"]
    assert B.tokens("\\frac{1}{2}") == ["\\frac", "1", "2"]


def test_near_copy_and_eligibility():
    import polars as pl
    texts = ["다음 이차방정식을 풀어라 x^2-5x+6=0", "다음 이차방정식을 풀어라 x^2-5x+6=0 ", "전혀 다른 문제입니다 가나다라마바사"]
    near, _ = B.near_copy_matrix(texts)
    assert near[0, 1] and not near[0, 2] and not near[0, 0]
    df = pl.DataFrame({"sib_cluster": ["a", "b", "c"], "dup_group": ["x", "y", "z"]})
    E = B.eligibility(df, near)
    assert not E[0, 1] and E[0, 2] and E[2, 0] and not E.diagonal().any()
    df2 = pl.DataFrame({"sib_cluster": ["a", "a", "c"], "dup_group": ["x", "y", "z"]})
    assert not B.eligibility(df2, np.zeros((3, 3), bool))[0, 1]


def test_top_idx_ties_deterministic_and_skips_masked():
    s = np.array([1.0, -np.inf, 1.0, 0.5], np.float32)
    tie = np.array([5, 0, 3, 1], np.uint64)
    assert list(B.top_idx(s, tie, 5)) == [2, 0, 3]


def test_recall_at_n():
    assert M.recall_at_n(["a", "b", "c", "d"], {"b", "d", "z"}, 3) == pytest.approx(1 / 3)
    assert M.recall_at_n(["a"], set(), 3) is None  # not scoreable


def test_mdd_paired_matches_normal_approx_and_scales():
    # large n: (z_.975 + z_.8) * sd / sqrt(n) = 2.8016 * sd / sqrt(n)
    assert M.mdd_paired(0.2, 10000) == pytest.approx(2.8016 * 0.2 / 100, rel=0.01)
    # small n needs a bigger difference; doubling sd doubles the MDD
    assert M.mdd_paired(0.2, 42) > M.mdd_paired(0.2, 120)
    assert M.mdd_paired(0.4, 42) == pytest.approx(2 * M.mdd_paired(0.2, 42), rel=1e-6)


def test_graded_ndcg_perfect_halfgrade_and_empty():
    pool = [3, 2.5, 2, 1, 0, 0]
    assert M.graded_ndcg_at_k([3, 2.5, 2, 1, 0], pool) == pytest.approx(1.0)
    d = 1 / np.log2(np.arange(2, 7))
    ideal = 3 * d[0] + 2.5 * d[1] + 2 * d[2] + 1 * d[3]
    assert M.graded_ndcg_at_k([0, 3, 0, 0, 0], pool) == pytest.approx(3 * d[1] / ideal)
    assert M.graded_ndcg_at_k([1.5, 0], pool) == pytest.approx(1.5 * d[0] / ideal)   # short list
    assert M.graded_ndcg_at_k([0, 0, 0], [0, 0]) == 0.0                              # empty ideal
    assert M.graded_ndcg_at_k([1, 1, 1, 1, 1, 3], [1, 1, 1, 1, 1, 3]) <= 1.0          # only top-k of the list is used
