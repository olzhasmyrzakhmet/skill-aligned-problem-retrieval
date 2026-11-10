from bank import idea_a_h1 as H


def test_exact_only_keeps_the_labelers_exact_and_can_drop_copies():
    labels = {("q", "a"): {"verdict": "exact", "relation": "story"}, ("q", "b"): {"verdict": "exact", "relation": "copy"}, ("q", "c"): {"verdict": "ok", "relation": "apply"}}
    assert H.exact_only({"q": ["a", "b", "c"]}, labels) == {"q": ["a", "b"]}
    assert H.exact_only({"q": ["a", "b", "c"]}, labels, True) == {"q": ["a"]}


def test_summary_counts_empty_lists_and_review_as_not_yes():
    v = {("q", "a"): "exact", ("q", "b"): "review", ("r", "c"): "no"}
    s = H.summarize({"q": ["a", "b"], "r": ["c"], "e": []}, v)
    assert s["queries"] == 3 and s["shown"] == 3 and s["yes"] == 1
    assert s["yes_share_of_shown"] == round(1 / 3, 4)
    assert s["share_of_queries_with_a_yes"] == round(1 / 3, 4)
    assert s["mean_yes_at_5"] == round(1 / 3, 4)


def test_summary_of_nothing_shown_has_no_share():
    assert H.summarize({"e": []}, {})["yes_share_of_shown"] is None


def test_score_cut_keeps_only_results_at_or_above_the_cut_and_empty_lists():
    s = {("q", "a"): 0.9, ("q", "b"): 0.7021, ("q", "c"): 0.5}
    assert H.score_cut({"q": ["a", "b", "c"], "e": []}, s, H.H3_CUT) == {"q": ["a", "b"], "e": []}
