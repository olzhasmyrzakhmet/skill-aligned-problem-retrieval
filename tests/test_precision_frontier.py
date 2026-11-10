import numpy as np
import pytest

from pilot.precision_frontier import oracle_bounds, residual_cosine, select_lists, pooled_metrics


def test_oracle_caps_each_query_and_does_not_treat_missing_labels_as_negatives():
    rows = [{"qid": "a", "cid": str(i), "good": True} for i in range(7)]
    rows += [{"qid": "b", "cid": "x", "good": False}]
    bound = oracle_bounds(rows, ["a", "b", "unknown"])
    assert bound["known_good"] == 7
    assert bound["oracle_good_at5"] == 5
    assert bound["oracle_fixed_p5"] == pytest.approx(1 / 3)
    assert bound["queries_with_no_known_good"] == 2
    assert bound["scope"] == "known_judged_pool_only"


def test_surface_residual_discards_only_its_direction_and_marks_zero_vectors():
    m = np.array([[1., 1.], [0., 1.], [1., 0.]])
    s = np.array([[1., 0.], [1., 0.], [1., 0.]])
    score = residual_cosine(m, m, s, s)
    assert score[:2] == pytest.approx([1, 1])
    assert np.isnan(score[2])


def test_selection_uses_scores_only_respects_threshold_and_keeps_query_coverage_explicit():
    rows = [{"qid": "q", "cid": str(i), "good": i == 0} for i in range(6)]
    lists = select_lists(rows, np.array([.1, .8, .7, .6, .5, .4]), ["q", "empty"], .5)
    assert lists == {"q": ["1", "2", "3", "4"], "empty": []}
    result = pooled_metrics(rows, lists)
    assert result["shown"] == 4
    assert result["good_share"] == 0
    assert result["query_coverage"] == .5
    assert result["fixed_p5"] == 0


def test_empty_lists_have_unknown_precision_and_zero_yield():
    result = pooled_metrics([], {"q": []})
    assert result["good_share"] is None
    assert result["good_per_query"] == 0
    assert result["query_coverage"] == 0


def test_same_intention_with_other_technique_is_not_counted_as_strict_same_idea():
    rows = [{"qid": "q", "cid": str(i), "good": i < 3, "template": i == 3, "final": grade}
            for i, grade in enumerate([2., 2.5, 3., 3.])]
    result = pooled_metrics(rows, {"q": ["0", "1", "2", "3"]})
    assert result["good_share"] == .75
    assert result["good_share_final_ge2_5"] == .5
    assert result["good_share_final_eq3"] == .25
