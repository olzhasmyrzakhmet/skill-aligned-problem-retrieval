import pytest

from bank import precision_fix as P


def row(grade=3, t2=0, jac=0.0, haiku=0, y=False):
    return {"grade": grade, "t2": t2, "jac": jac, "haiku": haiku, "y_or": y}


def test_category_reading():
    assert P.category(3.0, True) == "template"
    assert P.category(2.0, False) == "good"
    assert P.category(1.5, False) == "wrong"


def test_rule_flags_grade3_and_t2_only():
    rows = [row(3, t2=1), row(2, t2=1), row(3, t2=0), row(2, haiku=1)]
    assert P.rule_flags(rows, None, True) == [True, False, False, True]


def test_rule_flags_jaccard_or_and_none_t2():
    rows = [row(3, t2=0, jac=0.7), row(3, t2=None, jac=0.1)]
    assert P.rule_flags(rows, 0.6, True) == [True, False]
    assert P.rule_flags(rows, None, True) == [False, False]


def test_prf_edge_cases():
    m = P.prf([False, False], [True, False])
    assert m["precision"] is None and m["recall"] == 0.0
    m = P.prf([True, True, False], [True, False, True])
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def test_best_jac_thr_none_when_jaccard_does_not_help():
    rows = [row(3, t2=1, jac=0.2, y=True) for _ in range(5)] + [row(3, t2=0, jac=0.9, y=False) for _ in range(5)]
    assert P.best_jac_thr(rows) is None


def test_display_list_refills_and_keeps_order():
    assert P.display_list(list("abcdefg"), {"a", "c"}, 3) == ["b", "d", "e"]
    assert P.display_list(["a"], {"a"}) == []


def test_good_share_and_paired_diff():
    good = {("q1", "a"): True, ("q1", "b"): False, ("q2", "c"): True, ("q2", "d"): True}
    base = {"q1": ["a", "b"], "q2": ["c", "d"]}
    better = {"q1": ["a"], "q2": ["c", "d"]}
    assert P.good_share(base, good, ["q1", "q2"]) == 0.75
    r = P.paired_diff_ci(better, base, good, ["q1", "q2"], n_boot=200)
    assert r["delta"] == pytest.approx(1.0 - 0.75)
    assert r["ci_lo"] <= r["delta"] <= r["ci_hi"]


def test_adopt_rule_each_condition_can_fail():
    ok = P.adopt_rule(0.75, 0.08, 0.02, 0.10, -0.01)
    assert ok["adopt"]
    assert not P.adopt_rule(0.69, 0.08, 0.02, 0.10, 0.0)["adopt"]
    assert not P.adopt_rule(0.75, 0.08, 0.0, 0.10, 0.0)["adopt"]      # CI lower must be > 0
    assert not P.adopt_rule(0.75, 0.04, 0.02, 0.10, 0.0)["adopt"]
    assert not P.adopt_rule(0.75, 0.08, 0.02, 0.16, 0.0)["adopt"]
    assert not P.adopt_rule(0.75, 0.08, 0.02, 0.10, -0.03)["adopt"]


def rows20(q="q"):
    # (cid, z_rank, grade, template): c1..c4 similar, c5 grade 1
    spec = [("c1", 1, 3, 0), ("c2", 2, 2, 0), ("c3", 3, 3, 0), ("c4", 4, 2, 0), ("c5", 5, 1, 0), ("c6", 6, 3, 1), ("c7", 7, 2, 0)]
    return [{"cid": c, "z_rank": z, "grade": g, "template": t} for c, z, g, t in spec]


def test_apply_pipeline_demotes_per_frozen_rules():
    q = "Q"
    t2 = {"Q|c1": 1, "Q|c3": 0, "Q|c2": 1}                       # c2 is grade 2: T2 flag ignored
    low = {("Q", "c4"): (1, 0), ("Q", "c2"): (2, 0), ("Q", "c1"): (0, 0)}  # c1 is grade 3: low grade ignored
    r = P.apply_pipeline(q, rows20(), t2, low)
    assert r["R20"] == ["c1", "c3", "c2", "c4", "c7"]
    assert r["D1_template"] == ["c1"] and r["D2_weak"] == ["c4"]
    assert r["R20+D"] == ["c3", "c2", "c7"]


def test_apply_pipeline_missing_low_reply_is_not_demoted():
    r = P.apply_pipeline("Q", rows20(), {}, {})
    assert r["R20+D"] == r["R20"]


def test_system_stats_counts_and_recall():
    J = {("q", "a"): {"final": 3.0, "y_or": True, "y_and": False}, ("q", "b"): {"final": 2.0, "y_or": False, "y_and": False},
         ("q", "c"): {"final": 1.0, "y_or": False, "y_and": False}}
    base = {"q": ["a", "b", "c"]}
    s = P.system_stats({"q": ["b", "c"]}, J, ["q"], base)
    assert (s["good"], s["template"], s["wrong"]) == (1, 0, 1)
    assert s["template_recall_vs_R20"] == 1.0 and s["good_kept_vs_R20"] == 1.0
    assert P.system_stats({"q": []}, J, ["q"])["empty_share"] == 1.0


def test_v2_prompt_keeps_the_reply_format_and_placeholders():
    from bank import rerank
    assert "{q}" in P.PROMPT_V2 and "{c}" in P.PROMPT_V2 and rerank.NEEDLE.split("nothing else:")[1] in P.PROMPT_V2
    assert "grade 0 and template=1" in P.PROMPT_V2


def test_final_rows_flags_and_order():
    rows = [r | {} for r in rows20()]
    out = P.final_rows(rows, {"Q|c1": 1}, {("Q", "c4"): (1, 0)}, "Q")
    by = {r["cid"]: r for r in out}
    assert by["c1"]["template"] == 1 and by["c1"]["t2"] == 1 and by["c4"]["weak"] == 1 and by["c4"]["template"] == 0
    assert by["c6"]["template"] == 1 and by["c6"]["t2"] == 0       # Haiku template stays a template
    shown = [r["cid"] for r in out if r["grade"] >= 2 and not r["template"] and not r["weak"]]
    assert shown == ["c3", "c2", "c7"]                              # same list as apply_pipeline
    assert [r["new_rank"] for r in out] == list(range(1, 8))
    assert [r["cid"] for r in out] == ["c3", "c2", "c7", "c5", "c4", "c1", "c6"]


def test_answer_display_hides_weak_and_uses_strict_no_analog_only_with_weak_column():
    from bank import answer
    base = [{"qid": "q", "idea": "i", "cid": "a", "z_rank": 1, "grade": 2, "template": 0, "new_rank": 1},
            {"qid": "q", "idea": "i", "cid": "b", "z_rank": 2, "grade": 3, "template": 1, "new_rank": 2}]
    old = answer.display(base)
    assert [x["cid"] for x in old["similar"]] == ["a"] and not old["no_analog"]
    new = answer.display([r | {"weak": 1 if r["cid"] == "a" else 0} for r in base])
    assert new["similar"] == [] and [x["cid"] for x in new["same_template"]] == ["b"]
    assert new["no_analog"] is True
