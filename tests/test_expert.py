import json
import re

import pytest

from bank import build_expert as E


def mk(g, q, c, y_or=False, y_and=False):
    return {"qid": q, "cid": c, "group": g, "y_or": y_or, "y_and": y_and}


def test_group_rules():
    good = {"final": 3.0, "y_or": False, "y_and": False}
    one = {"final": 3.0, "y_or": True, "y_and": False}
    low = {"final": 1.5, "y_or": True, "y_and": True}
    g = E.group_of
    assert g(low, True, False, False, False) == "wrong" and g(low, True, False, True, False) == "same_story_other_idea"
    assert g({"final": 3.0, "y_or": True, "y_and": True}, True, True, False, True) == "template_both"
    assert g(good, True, True, False, True) == "story_change" and g(one, True, True, False, True) == "story_change"
    assert g(one, True, False, False, True) == "template_disputed"
    assert g(good, False, False, False, False) == "good_outside" and g(good, True, False, False, False) is None


def test_pick_uses_each_problem_once_and_is_deterministic():
    pairs = [mk(g, f"q{g}{k}", f"c{g}{k}") for g in E.GROUPS for k in range(6)] + [mk("wrong", "qtemplate_both0", "x")]
    a, b = E.pick(pairs, exclude={}), E.pick(list(reversed(pairs)), exclude={})
    assert a == b and len(a) == sum(E.SIZES.values()) == 15
    ids = [p["qid"] for p in a] + [p["cid"] for p in a]
    assert len(ids) == len(set(ids))
    assert all(sum(p["group"] == g for p in a) == n for g, n in E.SIZES.items())
    screened = a[0]["qid"]
    assert screened not in {p["qid"] for p in E.pick(pairs, exclude={screened: "broken"})}


KEY = {"pairs": [{"label": "E01", "group": "template_both", "y_or": True}, {"label": "E02", "group": "story_change", "y_or": False},
                 {"label": "E03", "group": "wrong", "y_or": False}, {"label": "E04", "group": "template_disputed", "y_or": True}]}


def test_score_keeps_both_readings_of_the_boundary():
    ans = {"answers": {"E01": {"kind": "A", "next": "no"}, "E02": {"kind": "C", "next": "yes"}, "E03": {"kind": "U"}, "E04": {"kind": "B", "next": "depends"}}}
    r = E.score_rows(ans, KEY)
    assert r["answered"] == 3 and r["total"] == 4
    assert r["kind_by_group"]["wrong"]["U"] == 1
    assert r["agree_with_llm_flag_if_template_is_A"] == pytest.approx(2 / 3)
    assert r["agree_with_llm_flag_if_template_is_A_or_B"] == 1.0
    assert r["give_next_share_by_group"]["story_change"] == 1.0 and r["give_next_share_by_group"]["template_disputed"] is None


def test_score_handles_no_answers():
    r = E.score_rows({"answers": {}}, KEY)
    assert r["answered"] == 0 and r["agree_with_llm_flag_if_template_is_A"] is None and r["kind_by_group"]["wrong"]["unanswered"] == 1


def test_built_page_is_blind():
    if not E.PAGE.exists():
        pytest.skip("page not built")
    html = E.PAGE.read_text(encoding="utf-8")
    assert E.leaks(html) == []
    key = json.loads(E.KEY.read_text(encoding="utf-8"))
    assert len(key["pairs"]) == 15
    data = json.loads(re.search(r'id="data" type="application/json">(.*?)</script>', html, re.S).group(1).replace("<\\/", "</"))
    assert [d["id"] for d in data] == [p["label"] for p in key["pairs"]]
    assert all(set(d) == {"id", "a", "b"} for d in data)
