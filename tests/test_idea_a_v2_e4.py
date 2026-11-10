from bank.idea_a_v2 import e4


def _r(q, c, v):
    return {"qid": q, "cid": c, "verdict": v}


def test_training_choice_is_balanced_and_caps_each_query():
    rows = [_r("q", f"y{k}", "exact") for k in range(10)] + [_r("q", f"n{k}", "no") for k in range(10)] + [_r("r", "a", "ok"), _r("r", "b", "no")]
    got = e4.choose_training(rows, n_per_class=3, cap=2)
    assert sum(r["verdict"] in e4.YES for r in got) == 3 and sum(r["verdict"] == "no" for r in got) == 3
    got = e4.choose_training(rows, n_per_class=100, cap=2)
    assert sum(r["qid"] == "q" for r in got) == 4 and len(got) == 6


def test_training_choice_is_deterministic():
    rows = [_r(f"q{k}", f"c{k}", "exact" if k % 2 else "no") for k in range(50)]
    assert e4.choose_training(rows, 10, 1) == e4.choose_training(rows, 10, 1)


def test_auc_known_values_and_ties():
    assert e4.auc([1, 1, 0, 0], [4, 3, 2, 1]) == 1.0
    assert e4.auc([1, 1, 0, 0], [1, 2, 3, 4]) == 0.0
    assert e4.auc([1, 0], [5, 5]) == 0.5
    assert e4.auc([1, 1], [1, 2]) is None


def test_curve_keeps_the_top_share():
    assert e4.curve([1, 1, 0, 0], [4, 3, 2, 1], (0.5,)) == {"top_50": 1.0}
