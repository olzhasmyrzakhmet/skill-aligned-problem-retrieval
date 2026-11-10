from bank.idea_a_v2 import c1


def _r(c, v, k):
    return {"cid": c, "verdict": v, "z_rank": k}


def test_kappa_known_values():
    assert c1.kappa([True, False], [True, False]) == 1.0
    assert c1.kappa([True, True, False, False], [True, False, True, False]) == 0.0


def test_shown_is_exact_by_rank_one_per_family_at_most_five():
    rows = [_r(f"c{k}", "exact", 8 - k) for k in range(8)] + [_r("x", "ok", 0)]
    fam = {"c7": "f", "c6": "f"}
    assert c1.shown(rows, fam) == ["c7", "c5", "c4", "c3", "c2"]


def test_compare_counts_identical_and_lost():
    base = {"q": [_r("a", "exact", 1), _r("b", "exact", 2), _r("c", "no", 3)]}
    other = {"q": [_r("a", "exact", 1), _r("b", "ok", 2), _r("c", "no", 3)]}
    got = c1.compare(base, other, {})
    assert got["yes_no_agreement"] == 1.0 and got["baseline_shown_lost"] == 1 and got["shown_identical_queries"] == 0 and got["shown_jaccard"] == 0.5
