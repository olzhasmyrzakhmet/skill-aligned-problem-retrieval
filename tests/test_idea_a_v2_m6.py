from bank.idea_a_v2 import m6


def _r(cid, verdict, rank=1):
    return {"cid": cid, "verdict": verdict, "z_rank": rank}


def test_oracle_counts_one_problem_per_family_and_caps_at_five():
    fam = {"a": "f", "b": "f"}
    rows = [_r("a", "exact"), _r("b", "exact"), _r("c", "ok"), _r("d", "no")]
    assert m6.oracle_at_5(rows, fam) == (2, 1)
    many = [_r(str(k), "exact") for k in range(9)]
    assert m6.oracle_at_5(many, {}) == (5, 5)


def test_summary_counts_unlabeled_queries_as_empty():
    s = m6.summarize({"q": [_r("a", "exact", 1), _r("b", "no", 6)]}, ["q", "lost"], {})
    assert s["queries_labeled"] == 1
    assert s["queries_with_a_yes"] == 0.5
    assert s["top5_yes_share"] == 1.0
    assert s["top20_yes_share"] == 0.5
