import importlib
import importlib.util

import numpy as np
import pytest


def implementation():
    assert importlib.util.find_spec("pilot.strict_relation_replay") is not None, "strict relation implementation absent"
    return importlib.import_module("pilot.strict_relation_replay")


def test_clause_alignment_preserves_partial_and_directional_coverage():
    m = implementation()
    assert m.split_clauses(" first step ; ; second step; ") == ["first step", "second step"]
    score = m.clause_alignment(np.array([[1.], [0.]]))
    assert score == pytest.approx([1., .5, 1., .75])
    assert m.clause_alignment(np.empty((0, 2))) == pytest.approx([0., 0., 0., 0.])


@pytest.mark.parametrize("intent,want", [
    ("Evaluate the expression using roots of a quadratic", "evaluate_expression"),
    ("Find the sum of roots of a quadratic", "evaluate_expression"),
    ("Find roots of a quadratic equation", "solve_roots"),
    ("Find the parameter for a repeated root", "find_parameter"),
    ("Count real roots of a quadratic equation", "count"),
    ("Classify triangles by their angles", "classify"),
    ("Use an auxiliary construction", "other"),
])
def test_goal_roles_distinguish_action_despite_shared_root_words(intent, want):
    assert implementation().goal_role(intent) == want


def test_unknown_goal_is_not_claimed_compatible_or_incompatible():
    m = implementation()
    assert m.goal_compatibility("solve_roots", "evaluate_expression") == [0., 1.]
    assert m.goal_compatibility("solve_roots", "solve_roots") == [1., 0.]
    assert m.goal_compatibility("other", "other") == [0., 0.]


def test_strict_label_requires_exact_grade3_and_known_absence_of_template():
    m = implementation()
    assert m.strict_label(3., False) is True
    assert m.strict_label(2.5, False) is False
    assert m.strict_label(3., True) is False
    assert m.strict_label(None, False) is None
    assert m.strict_label(3., None) is None


def test_model_targets_reject_unknown_instead_of_casting_it_to_false():
    m = implementation()
    assert m.known_targets([True, False]).tolist() == [True, False]
    with pytest.raises(ValueError, match="unknown"):
        m.known_targets([True, None])


def test_unknown_candidates_do_not_become_false_positives_or_complete_precision():
    m = implementation()
    labels = {("q", "yes"): True, ("q", "no"): False}
    stats = m.strict_metrics(labels, {"q": ["yes", "no", "unknown"], "empty": []})
    assert stats["shown"] == 3
    assert stats["unknown"] == 1
    assert stats["precision"] is None
    assert stats["known_precision"] == .5
    assert stats["precision_lower"] == pytest.approx(1 / 3)
    assert stats["precision_upper"] == pytest.approx(2 / 3)
    assert stats["strict_per_query_lower"] == .5
    assert stats["query_coverage"] == .5
    assert stats["fixed_p5_lower"] == .1


def test_empty_results_have_no_precision_and_no_yield():
    stats = implementation().strict_metrics({}, {"q": []})
    assert stats["precision"] is None
    assert stats["precision_lower"] is None
    assert stats["strict_per_query_lower"] == 0
    assert stats["query_coverage"] == 0


def test_fixed_p5_caps_slots_even_when_retrieval_returns_twenty_candidates():
    m = implementation()
    labels = {("q", str(i)): True for i in range(20)}
    stats = m.strict_metrics(labels, {"q": [str(i) for i in range(20)]})
    assert stats["strict"] == 20
    assert stats["fixed_p5_lower"] == 1.
    assert stats["fixed_p5_upper"] == 1.


def test_tfidf_vocabulary_is_fitted_without_test_items_and_alignment_is_real():
    m = implementation()
    dna = {
        "train": {"intent": "evaluate expression", "move": "factor expression", "plan": "factor expression; substitute value"},
        "same": {"intent": "evaluate expression", "move": "factor expression", "plan": "factor expression; substitute value"},
        "test": {"intent": "invisibleword", "move": "invisibleword", "plan": "invisibleword"},
    }
    profile = m.RelationProfiles(dna, ["train"])
    a = profile.pair_features([{"qid": "train", "cid": "same"}, {"qid": "train", "cid": "test"}])
    assert a.shape == (2, 10)
    assert a[0, :2] == pytest.approx([1., 1.])
    assert a[0, 4:8] == pytest.approx([1., 1., 1., 1.])
    assert a[1, :8] == pytest.approx(np.zeros(8))
