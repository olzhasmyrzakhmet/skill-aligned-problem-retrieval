import json

from pilot import catalogue as K
from pilot import config as C
from pilot import gold_eval as G
from pilot.kernels import label as L

V3 = C.PILOT_DIR / "claude_audit" / "catalogue_v3.json"
ITEM = {"id": "x", "prob": "P", "block": "B", "steps": []}


def _defs():
    cat = json.loads(V3.read_text(encoding="utf-8"))
    job = {**K.prompt_entries(cat)}
    return cat, L.build_defs(job), [e["name"] for e in cat["entries"]]


def test_v3_prompt_has_definition_cue_exclusion_priority_for_every_entry():
    cat, defs, names = _defs()
    assert len(names) == 17
    for v in (0, 1):
        p = L.prompt_b(ITEM, names[::-1], v, defs)  # reversed order: priority must not depend on list order
        for e in cat["entries"]:
            assert f"{e['name']}: {e['description']}" in p
            assert f"단서: {e['cue']}" in p and "→ 아님:" in p
        assert cat["tie_break"] in p
        assert "기타:" in p
        assert p.index("[선택 규칙]") > p.rindex("단서:")  # rule after the option list


def test_prompt_without_defs_is_names_only_v1():
    p = L.prompt_b(ITEM, ["가", "나"], 0)
    assert "1. 가\n2. 나" in p and "[선택 규칙]" not in p


def test_no_hard_case_lists_in_what_the_model_sees():
    cat, defs, _ = _defs()
    blob = json.dumps(defs, ensure_ascii=False) + cat["tie_break"]
    assert "Трудн" not in blob and "hard" not in blob.lower()
    assert not any(len(i) == 36 and i.count("-") == 4 for i in blob.split())  # no item ids shown


def test_class_names_are_not_substrings_of_each_other():
    cat, _, names = _defs()
    allnames = names + ["기타"]
    assert not [(a, b) for a in allnames for b in allnames if a != b and a in b]
    assert len(set(allnames)) == len(allnames)


def test_match_name_parse_failures_are_not_silently_other():
    names = ["근의 공식", "다항식의 전개"]
    assert L.match_name("근의 공식", names) == "근의 공식"
    assert L.match_name("3. 다항식의 전개", names) == "다항식의 전개"
    assert L.match_name("기타", names) == "기타"
    assert L.match_name("잘 모르겠다", names) is None  # was 기타 before
    assert L.match_name("", names) is None
    assert L.match_name("아마 근의 공식 같다", names) == "근의 공식"


def test_answer_key_detector():
    key = "2 이차방정식의 근의 공식\n015, -1, 5\n02(1) x=1 (2) x=2\n03-2, 1\n04(1) x=1 (2) x=3 (3) x (4) y\n05(1) a (2) b\n06(1) c"
    assert K.is_answer_key(key)
    eight = "04 (1) a (2) b\n(3) c (4) d\n(5) e (6) f\n(7) g (8) h"
    assert K.is_answer_key(eight)
    normal = "(1) x^2-4=(x+2)(x-2)\n(2) 2x^2+x-1=(2x-1)(x+1)\n(3) 답 x=1 (4) 합은 3\n따라서 구하는 값은 7이다."
    assert not K.is_answer_key(normal)
    assert not K.is_answer_key("")


def test_gold_eval_counts_unparsed_as_wrong_and_agreement():
    gold = {"a": "X", "b": "Y", "c": "X", "d": "Z"}
    lb = {"0": {"a": "X", "b": "X", "c": "__UNPARSED__", "d": "Z"},
          "1": {"a": "X", "b": "Y", "c": "__UNPARSED__", "d": "Y"}}
    r = G.evaluate(gold, lb)
    assert r["variant0"]["accuracy"] == 0.5 and r["variant1"]["accuracy"] == 0.5
    assert r["variant0"]["unparsed"] == 1
    assert r["two_prompt_agreement"] == 0.25  # only 'a' (c agrees but both unparsed)
    x = r["variant0"]["per_class"]["X"]
    assert x["tp"] == 1 and x["precision"] == 0.5 and x["recall"] == 0.5


def test_gold_eval_maps_names_to_ids():
    cat = {"entries": [{"name": "근의 공식", "id": "quad_formula"}]}
    out = G.to_ids({"0": {"a": "근의 공식", "b": "기타", "c": "__UNPARSED__"}}, cat)
    assert out["0"] == {"a": "quad_formula", "b": "other", "c": "__UNPARSED__"}
