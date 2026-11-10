import importlib
import importlib.util

import pytest


def module():
    assert importlib.util.find_spec("pilot.qwen_query_crossfit") is not None, "crossfit implementation absent"
    return importlib.import_module("pilot.qwen_query_crossfit")


def test_endpoint_purge_removes_heldout_query_on_either_side():
    m = module()
    rows = [{"pair_id": "test", "qid": "held", "cid": "a"},
            {"pair_id": "leak", "qid": "train", "cid": "held"},
            {"pair_id": "keep", "qid": "train", "cid": "a"}]
    train, test, purged = m.purged_split(rows, {"held"})
    assert train == [2]
    assert test == [0]
    assert purged == [1]
    assert not {rows[i][k] for i in train for k in ("qid", "cid")} & {"held"}


def test_fold_uses_fixed_sha256_not_python_hash():
    assert module().fold_of("") == 2
    assert module().fold_of("abc") == 4


def test_unknown_scores_and_labels_never_become_negative_training_rows():
    m = module()
    row = {"final": 3., "template": False, "strict": True, "broad": True}
    assert m.stage_targets([row], "strict") == ([True], [0], [True])
    with pytest.raises(ValueError, match="unknown"):
        m.stage_targets([dict(row, template=None)], "strict")
    with pytest.raises(ValueError, match="unknown"):
        m.require_complete_scores({"p": None}, ["p"])


def test_notclone_stage_is_conditioned_on_relevance_and_keeps_relevant_templates():
    rows = [{"final": 3., "template": False, "strict": True, "broad": True},
            {"final": 3., "template": True, "strict": False, "broad": False},
            {"final": 2., "template": False, "strict": False, "broad": True},
            {"final": 0., "template": True, "strict": False, "broad": False}]
    assert module().stage_targets(rows, "strict") == ([True, True, False, False], [0, 1], [True, False])
    assert module().stage_targets(rows, "broad") == ([True, True, True, False], [0, 1, 2], [True, False, True])


def test_threshold_drops_below_cutoff_without_refill_and_respects_zero_P_cap():
    m = module()
    rows = [{"pair_id": "a", "qid": "q", "cid": "a"},
            {"pair_id": "b", "qid": "q", "cid": "b"},
            {"pair_id": "c", "qid": "emptyP", "cid": "c"}]
    scores = {"a": .8, "b": .3, "c": .9}
    assert m.policy(rows, scores, {"q": 2, "emptyP": 0}, .5) == {"q": ["a"], "emptyP": []}
    assert m.policy(rows, scores, {"q": 1, "emptyP": 1}, 0.) == {"q": ["a"], "emptyP": ["c"]}
