import pytest
from pilot import human_reference as H


def test_export_validation_preserves_labels_and_rejects_bad_provenance():
    key = [{"pair_id": "p", "query_id": "q", "cand_id": "c"}]
    assert H.validate_export([{"pair_id": "p", "grade": 3}], key)["p"]["grade"] == 3
    for rows in ([{"pair_id": "p", "grade": 3}] * 2,
                 [{"pair_id": "unknown", "grade": 3}],
                 [{"pair_id": "p", "grade": 4}],
                 [{"pair_id": "p", "grade": 3, "query_id": "other"}], []):
        with pytest.raises(ValueError):
            H.validate_export(rows, key)


def test_raw_human_score_is_independent_of_machine_template_flag():
    human = {("q", "c"): 3.0}
    r = H.metrics_for_lists(human, {"q": ["c"]}, ["q"])
    assert r["ndcg_at5"] == 1.0 and r["p_at5"] == pytest.approx(.2)
    assert r["judged_at5"] == 1.0


def test_unlabelled_candidates_are_unknown_not_negative():
    r = H.metrics_for_lists({("q", "a"): 3.0}, {"q": ["a", "b"]}, ["q"])
    assert r["ndcg_at5"] is None and r["p_at5"] is None
    assert r["unknown_slots"] == 1 and r["p_at5_bounds"] == pytest.approx([.2, .4])


def test_review_never_invents_a_template_label_and_keeps_previous_grade():
    records = [{"pair_id": "p", "human_grade": 3, "human_template": None, "context": None}]
    out = H.merge_review(records, {"version": 1, "answers": {"p": {"template": False, "context": "ok"}}})
    assert out[0]["human_grade"] == 3 and out[0]["human_template"] is False
    assert H.merge_review(records, {"version": 1, "answers": {}})[0]["human_template"] is None
    for export in ({"version": 2, "answers": {}}, {"version": 1, "answers": {"z": {}}},
                   {"version": 1, "answers": {"p": {"template": "false"}}}):
        with pytest.raises(ValueError):
            H.merge_review(records, export)


def test_autosave_is_namespaced_by_the_sources():
    assert H.review_namespace({"a": "x", "b": "y"}) == H.review_namespace({"b": "y", "a": "x"})
    assert H.review_namespace({"a": "x"}) != H.review_namespace({"a": "changed"})


def test_generated_review_javascript_parses():
    import re
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is only needed for generated-page syntax checking")
    record = {"pair_id": "p", "qid": "q", "cid": "c", "human_grade": 3, "machine_grade": 1,
              "machine_isomorph_or": False, "machine_isomorph_and": False}
    page = H.render_page({"source_hashes": {"x": "y"}}, [record])
    script = re.search(r"<script>(.*?)</script>", page, re.S).group(1)
    result = subprocess.run([node, "--check", "-"], input=script, encoding="utf-8", capture_output=True)
    assert result.returncode == 0, result.stderr
