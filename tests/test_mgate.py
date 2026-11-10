import json

import numpy as np
import pytest

from pilot import baselines as B
from pilot import mgate, pairs, prereg
from pilot.kernels.sampler import plan_batches


def test_gate_matrix_label_match_first_then_cosine():
    cos = np.array([[0.0, 0.9, 0.2, 0.5]], np.float32)
    E = np.array([[False, True, True, True]])
    S = mgate.gate_matrix(cos, E, np.array(["a"]), np.array(["a", "b", "a", "b"]))
    assert S[0, 0] == -np.inf  # ineligible
    order = np.argsort(-S[0])[:3]
    assert list(order) == [2, 1, 3]  # the only eligible same-label item first, then the rest by cosine


def test_f_sol_matrix_hand_computed():
    # query 0; candidates 1..3 (pool 3). Z_txt ranks: c1=1, c2=2, c3=3. S_sol ranks among block holders {1,3}: c3=1, c1=2,
    # rescaled by pool/holders = 3/2. c2 has no block -> takes its Z_txt rank in the S_sol slot.
    zt = np.array([[0, .9, .8, .7], [0] * 4, [0] * 4, [0] * 4], np.float32)
    ssol = np.zeros((4, 4), np.float32)
    ssol[0, 1], ssol[0, 3] = 0.1, 0.5
    has = np.array([True, True, False, True])
    E = np.ones((4, 4), bool)
    np.fill_diagonal(E, False)
    S = mgate.f_sol_matrix(zt, ssol, has, E, np.arange(4, dtype=np.uint64), np.array([0]))
    k = 60
    assert S[0, 1] == pytest.approx(1 / (k + 1) + 1 / (k + 2 * 1.5))
    assert S[0, 2] == pytest.approx(2 / (k + 2))  # no block: Z_txt rank in both slots
    assert S[0, 3] == pytest.approx(1 / (k + 3) + 1 / (k + 1 * 1.5))
    # query without a block -> exactly the Z_txt order for everybody
    S2 = mgate.f_sol_matrix(zt, ssol, np.array([False, True, False, True]), E, np.arange(4, dtype=np.uint64), np.array([0]))
    assert S2[0, 1] == pytest.approx(2 / (k + 1)) and S2[0, 3] == pytest.approx(2 / (k + 3))
    assert list(np.argsort(-S2[0])[:3]) == [1, 2, 3]


def test_f_sol_missing_blocks_are_neutral():
    # irrelevant block-holder at Z_txt rank 5 must not jump over a block-less candidate at Z_txt rank 1 when its S_sol rank is worst
    n = 7
    zt = np.zeros((n, n), np.float32)
    zt[0, 1:] = np.linspace(0.9, 0.3, n - 1)  # c1 best ... c6 worst
    has = np.array([True, False, True, True, True, True, True])  # c1 has no block; query has one
    ssol = np.zeros((n, n), np.float32)
    ssol[0, 2:] = [0.9, 0.8, 0.7, 0.6, 0.5]  # holders ranked in Z_txt order -> no reordering expected
    E = np.ones((n, n), bool)
    np.fill_diagonal(E, False)
    S = mgate.f_sol_matrix(zt, ssol, has, E, np.arange(n, dtype=np.uint64), np.array([0]))
    assert int(np.argmax(S[0])) == 1  # block-less top candidate stays first


def test_per_class_precision():
    y = np.array(["a", "a", "b", "b"])
    p = np.array(["a", "b", "b", "b"])
    pc = mgate.per_class(y, p)
    assert pc["a"]["precision"] == 1.0 and pc["a"]["recall"] == 0.5
    assert pc["b"]["precision"] == pytest.approx(2 / 3, abs=1e-3)


def test_plan_batches_one_anchor_per_method_and_drop_small_tail():
    methods = ["a"] * 5 + ["b"] * 3 + ["c"] * 3 + ["d"] * 3 + ["e"] * 1
    bs = plan_batches(methods, batch_size=4, rng=np.random.default_rng(0), min_batch=3)
    for b in bs:
        assert len({methods[i] for i in b}) == len(b) and 3 <= len(b) <= 4
    used = sum(len(b) for b in bs)
    assert used < len(methods)  # tail (fewer than 3 methods left) dropped, e.g. the extra 'a' anchors
    assert [len(b) for b in bs] == [len(b) for b in plan_batches(methods, 4, np.random.default_rng(5), 3)]  # size pattern deterministic


def test_cap_per_method_and_segment_limit():
    method = np.array(["a"] * 10 + ["b"] * 2 + ["c"] * 2)
    tie = np.arange(14, dtype=np.uint64)
    kept = pairs.cap_per_method(list(range(14)), method, tie, mult=3)  # median 2 -> cap 6
    assert sum(method[i] == "a" for i in kept) == 6 and sum(method[i] == "b" for i in kept) == 2
    wb, seg = np.array(["w"] * 14), np.array([1] * 7 + [2] * 7)
    out = pairs.limit_per_segment(list(range(14)), wb, seg, tie, k=4)
    assert len(out) == 8


def test_pick_negative_skips_false_negative_candidates():
    cos = np.array([0.0, 0.95, 0.80, 0.50], np.float32)
    n = pairs.pick_negative(cos, np.array([1, 2, 3]), pos_cos=0.9, tie=np.arange(4, dtype=np.uint64))
    assert n == 2  # 0.95 > 0.95 * 0.9 = 0.855 skipped; 0.80 is the hardest allowed
    assert pairs.pick_negative(cos, np.array([1]), pos_cos=0.9, tie=np.arange(4, dtype=np.uint64)) is None


def test_prereg_verify_detects_changes(tmp_path, monkeypatch):
    f1, f2 = tmp_path / "plan.md", tmp_path / "labels.bin"
    f1.write_text("plan v1")
    f2.write_bytes(b"labels")
    files = {"plan_md": f1, "labels_v3m_parquet": f2}
    doc = {"status": "FROZEN", "x": 1}
    doc["hashes"] = {"plan_md": prereg.sha256_file(f1), "labels_v3m_parquet": prereg.sha256_file(f2), "prereg_body_sha256": prereg.body_hash(doc)}
    p = tmp_path / "prereg.json"
    p.write_text(json.dumps(doc))
    assert prereg.verify(p, files) == (True, [])
    f1.write_text("plan v2")  # plan edited after freezing
    ok, why = prereg.verify(p, files)
    assert not ok and "plan_md changed" in why[0]
    f1.write_text("plan v1")
    doc["x"] = 2
    p.write_text(json.dumps(doc))  # body edited after freezing
    ok, why = prereg.verify(p, files)
    assert not ok and any("body" in w for w in why)
    doc["x"] = 1
    p.write_text(json.dumps(doc))
    assert prereg.verify(p, files) == (True, [])  # restored content verifies again: hashes, not mtime


def test_rank_helper_used_by_f_sol_is_hash_tiebroken():
    assert list(B.rank_in(np.array([1.0, 1.0]), np.array([2, 1], np.uint64))) == [2, 1]
