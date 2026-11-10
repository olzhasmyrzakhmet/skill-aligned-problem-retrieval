import random

from bank.idea_a_v2 import m2


def test_proportional_sums_to_n_and_stays_within_groups():
    out = m2.proportional({"a": 900, "b": 90, "c": 10}, 100)
    assert sum(out.values()) == 100 and out == {"a": 90, "b": 9, "c": 1}
    assert m2.proportional({"a": 1, "b": 1}, 2) == {"a": 1, "b": 1}


def test_draw_keeps_one_query_per_family_and_skips_taken_families():
    sem = {q: "s" for q in "abcd"}
    fam = {"a": "f1", "b": "f1", "c": "f2", "d": "f3"}
    got = m2.draw(list("abcd"), sem, fam, {"f3"}, 2, random.Random(0))
    assert len(got) == 2 and {fam[q] for q in got} == {"f1", "f2"}
