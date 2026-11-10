from bank import dna


def test_norm_answer_basic():
    assert dna.norm_answer("$x = 3$") == "3"
    assert dna.norm_answer("② 5") == "25"  # circled digit becomes a digit, spaces dropped
    assert dna.norm_answer("(1) $" + chr(92) + "dfrac{1}{2}$") == dna.norm_answer(chr(92) + "frac{1}{2}")
    assert dna.norm_answer("12 cm") == "12"
    assert dna.norm_answer(None) == ""


def test_answer_ok_cases():
    assert dna.answer_ok("3", "$x=3$") is True
    assert dna.answer_ok("4", "3") is False
    assert dna.answer_ok("3", "") is None
    assert dna.answer_ok("", "3") is False
    assert dna.answer_ok("(1) 2 (2) 7", "(1) 2 (2) 7") is True
    assert dna.answer_ok("2, 7", "(1) $2$ (2) $7$") is True
    assert dna.answer_ok("2, 8", "(1) $2$ (2) $7$") is False


def test_parse_dna():
    good = '```json\n{"answer":"3","intent":"a","move":"b","plan":["x","y"],"surface":"s","steps":"3","difficulty":2,"confidence":3}\n```'
    p = dna.parse_dna(good)
    assert p and p["plan"] == "x ; y" and p["steps"] == 3
    assert dna.parse_dna("no json") is None
    assert dna.parse_dna('{"answer":"3","intent":"","move":"b","plan":"p","surface":"s","steps":1,"difficulty":1,"confidence":1}') is None
    assert dna.parse_dna('{"answer":"3"}') is None


def test_choose_mode():
    s = {"off": {"match": 0.80, "krw": 0.2}, "low": {"match": 0.84, "krw": 0.4}, "medium": {"match": 0.85, "krw": 1.2}}
    assert dna.choose_mode(s)["mode"] == "low"  # off is 5 points below the best; medium is too dear
    s["off"]["match"] = 0.83
    assert dna.choose_mode(s)["mode"] == "off"
    s2 = {"off": {"match": 0.8, "krw": 2.0}, "low": {"match": 0.8, "krw": 3.0}}
    r = dna.choose_mode(s2)
    assert r["mode"] == "off" and r["cost_rule_met"] is False


def test_mcq_and_fractions():
    text = "다음 중 옳은 것은?\n① 3 ② 11 ③ 7 ④ 9 ⑤ 1"
    assert dna.answer_ok("②", "[MCQ2]", text) is True
    assert dna.answer_ok("③", "[MCQ2]", text) is False
    assert dna.answer_ok("11", "[MCQ2]", text) is True  # the value of choice 2
    assert dna.answer_ok("7", "[MCQ2]", text) is False
    assert dna.answer_ok("3/2", "$" + chr(92) + "frac{3}{2}$") is True
    assert dna.answer_ok("-8x²+16x-7", "$-8x^2+16x-7$") is True
    assert dna.answer_ok("65°", "$65(^{" + chr(92) + "circ})$") is True


def test_parse_ignores_reasoning_before_json():
    t = 'Sum: x^{2} ... {not json} then\n{"answer":"8","intent":"a","move":"b","plan":"p","surface":"s","steps":2,"difficulty":2,"confidence":3}'
    assert dna.parse_dna(t)["answer"] == "8"


def test_dt_template_and_featured_grade2():
    from bank import build_demo
    t = build_demo.DT_TEMPLATE
    assert "Decisive move" in t and "Solution checked against the answer key" in t
    assert "Very similar" not in t and "grade 3" not in t and "Difficulty is not shown" in t
    disp = {"q": {"idea": "", "similar": [{"cid": "c", "grade": 2}], "same_template": [], "no_analog": False}}
    sem = {"q": "중1-1", "c": "중1-1"}
    assert build_demo.select_featured(disp, sem, {"q", "c"}, n=5, n_none=0) == []  # default needs a grade-3 result
    assert build_demo.select_featured(disp, sem, {"q", "c"}, n=5, n_none=0, min_grade=2) == ["q"]


def test_dt_candidates_pass_production_eligibility():
    """Deviation 109: no DT candidate shares the query's sib_cluster (workbook) or dup_group, for eval8 queries (whose old DT lists had same-workbook results)."""
    import json
    import polars as pl
    from bank.fetch import BANK
    qs = json.loads((BANK / "eval8" / "queries.json").read_text(encoding="utf-8"))["queries"][:6]
    items = pl.read_parquet(BANK / "items.parquet").select("id", "sib_cluster", "dup_group")
    sib, dup = dict(items.select("id", "sib_cluster").iter_rows()), dict(items.select("id", "dup_group").iter_rows())
    lists = dna.d_threshold_lists(qs)
    assert sum(len(v) for v in lists.values()) > 0
    for q, cs in lists.items():
        assert all(sib[c] != sib[q] and dup[c] != dup[q] for c in cs[:50]), q
    old = json.loads((BANK / "eval8" / "rankings.json").read_text(encoding="utf-8"))["D"]
    assert any(sib[c] == sib[q] for q in qs for c in old[q]), "control: the old unfiltered D lists did contain same-workbook results"
