import pytest

from pilot import check as K


def test_wilson_known_values():
    lo, hi = K.wilson(47, 59)
    assert (round(lo, 3), round(hi, 3)) == (0.677, 0.88)  # matches result.json of audit 1
    assert K.wilson(0, 0) == (0.0, 1.0)
    lo, hi = K.wilson(10, 10)
    assert hi == pytest.approx(1.0) and lo < 1.0


def test_consensus_maps_merged_classes_and_drops_disagreement():
    a = [{"n": 1, "id": "i1", "method": "인수분해 공식 적용"}, {"n": 2, "id": "i2", "method": "근의 공식"},
         {"n": 3, "id": "i3", "method": "공통부분 치환"}]
    b = ["1 묶음·정리 후 인수분해", "2\t기타", "3 공통부분 치환", ""]
    assert K.audit_consensus(a, b) == {"i1": K.MERGED_NAME, "i3": "공통부분 치환"}
