import pytest

from bank import idea_a_adjudicate as A


def test_parse_answers_reads_lines_and_clears_relation_for_no():
    got = A.parse_answers("P001\texact\tapply\tsame\twhy\nP002\tno\tapply\tnone\twhy\n")
    assert got["P001"]["verdict"] == "exact" and got["P001"]["relation"] == "apply"
    assert got["P002"]["relation"] == "none"


@pytest.mark.parametrize("bad", ["P001\tmaybe\tapply\tsame\tr", "X1\texact\tapply\tsame\tr", "P001\texact\tnone\tsame\tr", "P001\texact", "P001\tok\tapply\tsame\tr\nP001\tno\tnone\tnone\tr"])
def test_parse_answers_refuses_bad_lines(bad):
    with pytest.raises(ValueError):
        A.parse_answers(bad)


def test_wilson_known_shape():
    low, high = A.wilson(9, 10)
    assert 0.55 < low < 0.60 and 0.97 < high < 1.0
    assert A.wilson(0, 0) == [0.0, 0.0]
