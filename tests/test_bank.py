import numpy as np
from PIL import Image

from bank.crops import overlapping_ids
from bank.kjob_bank import budget_s
from bank.neighbours import eligible_block, ngram_matrix
from pilot import baselines
from pilot.crops import make_crop


def test_crop_rule_is_pilot_rule_clamp_and_cap():
    img = Image.new("RGB", (1000, 1000), "white")
    crop, qc = make_crop(img, (-10, 0, 400, 400))  # clamped to page
    assert crop.size == (400, 400) and qc["area"] == 160_000 and not qc["in_bounds"]
    big, qc2 = make_crop(img, (0, 0, 1000, 1000))  # pixel cap 160k
    assert big.width * big.height <= 160_100
    _, qc3 = make_crop(img, (500, 500, 500, 600))  # empty box
    assert qc3["area"] == 0 and qc3["qc_flag"]


def test_overlapping_ids():
    boxes = [("a", 0, 0, 100, 100), ("b", 50, 0, 150, 100), ("c", 200, 200, 300, 300), ("d", 100, 0, 200, 100)]
    assert overlapping_ids(boxes) == {"a", "b", "d"}  # a-b 50% overlap, b-d 50%; touching a-d and c are not


def test_eligibility_matches_pilot_rule():
    texts = ["x^2-5x+6=0 solve the equation now", "x^2-5x+6=0 solve the equation now", "completely different text here ok",
             "another unrelated problem about triangles", "x^2-5x+6=0 solve the equation now"]
    sib = np.array(["s1", "s2", "s3", "s3", "s5"])
    dup = np.array(["d1", "d2", "d3", "d4", "d1"])
    X = ngram_matrix(texts)
    got = eligible_block(slice(0, 5), X, np.asarray(X.sum(1)).ravel(), sib, dup)
    near, _ = baselines.near_copy_matrix(texts)
    import polars as pl
    want = baselines.eligibility(pl.DataFrame({"sib_cluster": sib, "dup_group": dup}), near)
    assert (got == want).all()
    assert not got[0, 0] and not got[0, 1] and not got[0, 4]  # self, text near-copy, same dup_group
    assert got[0, 2] and not got[2, 3]  # other cluster ok; same sib_cluster excluded


def test_budget_guard():
    assert abs(budget_s("x", spent=0.0) - 3.6 * 3600) < 1
    assert abs(budget_s("x", spent=1.5) - 2.1 * 3600) < 1
    import pytest
    with pytest.raises(SystemExit):
        budget_s("x", spent=3.5)
