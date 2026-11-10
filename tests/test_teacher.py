import json
import re

import pytest

from bank import build_teacher as T


def test_candidates_union_shuffled_deterministic_and_ranks_kept():
    z, r = ["a", "b", "c", "d", "e"], ["c", "x", "a", "y", "z"]
    out = T.label_candidates("q1", z, r)
    assert out == T.label_candidates("q1", z, r)
    assert sorted(c["cid"] for c in out) == sorted(set(z) | set(r)) and len(out) == 8
    assert [c["label"] for c in out] == list("ABCDEFGH")
    by = {c["cid"]: c for c in out}
    assert by["c"]["Z_txt"] == 3 and by["c"]["R20D1"] == 1 and by["b"]["R20D1"] is None and by["x"]["Z_txt"] is None


def test_page_is_blind_and_key_not_in_page():
    p = T.PAGE
    if not p.exists():
        pytest.skip("page not built")
    html = p.read_text(encoding="utf-8")
    assert T.leaks(html) == []
    key = json.loads(T.KEY.read_text(encoding="utf-8"))
    assert not T.UUID.search(re.sub(r"data:image/webp;base64,[A-Za-z0-9+/=]+", "", html))
    assert "teacher_review_answers.json" in html and len(html.encode()) < T.MAX_BYTES
    assert len(key["queries"]) == 10
    assert all(f'"{cl}"' in html or cl in html for q in key["queries"].values() for cl in list(q["cands"])[:1])


def test_selection_excludes_earlier_sets_and_is_even():
    if not T.KEY.exists():
        pytest.skip("key not built")
    key = json.loads(T.KEY.read_text(encoding="utf-8"))
    qids = {q["qid"] for q in key["queries"].values()}
    assert not qids & T.excluded_ids()
    sems = sorted(q["semester"] for q in key["queries"].values())
    assert set(sems) == set(T.SEMESTERS)
    for q in key["queries"].values():
        assert q["qid"] not in {c["cid"] for c in q["cands"].values()}
        assert all(c["Z_txt"] or c["R20D1"] for c in q["cands"].values())


def test_old_answers_are_refused(tmp_path):
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"version": 1, "answers": {}}), encoding="utf-8")
    with pytest.raises(SystemExit):
        T.score(str(f))


KEY = {"queries": {f"Q{k}": {"cands": {f"Q{k}-A": {"Z_txt": 1, "R20D1": None}, f"Q{k}-B": {"Z_txt": None, "R20D1": 1},
                                       f"Q{k}-C": {"Z_txt": 2, "R20D1": 2}}} for k in (1, 2)}}


def test_score_per_system_and_paired():
    ans = {"answers": {"Q1-A": {"grade": 0, "template": False, "give": False}, "Q1-B": {"grade": 3, "template": True, "give": True},
                       "Q1-C": {"grade": 2, "template": False, "give": True}}}
    r = T.score_rows(ans, KEY)
    assert r["n_queries_paired"] == 1 and r["n_queries_total"] == 2
    assert r["systems"]["Z_txt"]["mean_grade"] == 1.0 and r["systems"]["R20D1"]["mean_grade"] == 2.5
    assert r["systems"]["R20D1"]["give_share"] == 1.0 and r["systems"]["R20D1"]["template_rate"] == 0.5
    assert r["paired_grade"]["mean_diff"] == 1.5 and r["paired_grade"]["final_better"] == 1
    # a same-template problem is not good whatever its grade (deviation 96): Q1-B grade 3 + template, Q1-C good, Q1-A grade 0
    assert r["systems"]["R20D1"]["good_share"] == 0.5 and r["systems"]["Z_txt"]["good_share"] == 0.5
    assert r["paired_good"]["mean_diff"] == 0.0 and r["paired_good"]["ties"] == 1
    assert r["paired_count"]["mean_diff"] == 0.0 and r["n_queries_counted"] == 1


def test_score_ignores_ungraded_and_handles_empty():
    r = T.score_rows({"answers": {"Q1-A": {"grade": None, "template": False, "give": False}}}, KEY)
    assert r["n_queries_paired"] == 0 and "paired_good" not in r and "paired_count" not in r and r["systems"]["Z_txt"]["mean_grade"] is None


def test_count_reading_does_not_reward_a_short_list_or_drop_an_empty_one():
    key = {"queries": {"S": {"cands": {"S-A": {"Z_txt": 1, "R20D1": 1}, "S-B": {"Z_txt": 2, "R20D1": 2}, "S-C": {"Z_txt": 3, "R20D1": None},
                                       "S-D": {"Z_txt": 4, "R20D1": None}, "S-E": {"Z_txt": None, "R20D1": None}}},
                       "E": {"cands": {"E-A": {"Z_txt": 1, "R20D1": None}}}}}
    good, bad = {"grade": 2, "template": False}, {"grade": 0, "template": False}
    r = T.score_rows({"S-A": good, "S-B": good, "S-C": good, "S-D": bad, "E-A": good}, key)
    # short list S: production 2 of 2 beats Z_txt 3 of 4 as a share, but holds fewer good results; query E has an empty production list
    assert r["paired_good"]["mean_diff"] == 0.25 and r["n_queries_counted"] == 2
    assert r["paired_count"]["mean_diff"] == -1.0 and r["paired_count"]["z_better"] == 2
