import pytest

from bank import idea_a_train2 as T


def test_exact_only_keeps_rows_whose_positive_is_exact():
    train = [{"anchor": "a"}, {"anchor": "b"}]
    ids = [{"qid": "q", "pos": "x"}, {"qid": "q", "pos": "y"}]
    assert T.exact_only(train, ids, {("q", "x"): "ok", ("q", "y"): "exact"}) == [{"anchor": "b"}]


def test_exact_only_refuses_lists_of_different_length():
    with pytest.raises(ValueError):
        T.exact_only([{}], [], {})


def test_patch_kernel_changes_the_one_line_and_needs_it_exactly_once():
    assert T.patch_kernel('x\nex = job["train"]\n') == 'x\nex = job.get("train_" + vname, job["train"])\n'
    with pytest.raises(ValueError):
        T.patch_kernel("nothing here")
