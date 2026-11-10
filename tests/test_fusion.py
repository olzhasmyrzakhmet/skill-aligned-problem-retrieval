import numpy as np
import pytest

from pilot import baselines as B


def test_rrf_fuse_hand_computed():
    r1, r2 = np.array([1, 2, 3]), np.array([3, 1, 2])
    out = B.rrf_fuse([r1, r2], k=60)
    assert out[0] == pytest.approx(1 / 61 + 1 / 63)
    assert out[1] == pytest.approx(1 / 62 + 1 / 61)
    assert out.argmax() == 1 or out.argmax() == 0  # items 0 and 1 beat item 2
    assert out[2] < min(out[0], out[1])


def test_rank_in_ties_by_hash():
    s = np.array([0.5, 0.9, 0.5])
    r = B.rank_in(s, np.array([5, 1, 2], np.uint64))
    assert list(r) == [3, 1, 2]
