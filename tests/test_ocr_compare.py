from bank.acceptance_set import KW_IDENT, parse_label, side_counts, sum_and_product_given, summarise
from bank.ocr_compare import bbox_px, inside_frac, outcome, parse_verdict, pick_sample, tally, vlm_text, wilson, x_is_vlm


def test_wilson_known_value_and_edges():
    lo, hi = wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    assert wilson(0, 0) == (0.0, 1.0)
    lo0, hi0 = wilson(0, 20)
    assert lo0 == 0.0 and 0.1 < hi0 < 0.2


def test_bbox_scales_by_real_image_size_not_a_fixed_one():
    assert bbox_px([100, 200, 500, 400], (1000, 2000)) == (100, 400, 500, 800)
    assert bbox_px([100, 200, 500, 400], (500, 1000)) == (50, 200, 250, 400)


def test_inside_frac():
    assert inside_frac((0, 0, 10, 10), (0, 0, 100, 100)) == 1.0
    assert inside_frac((50, 0, 150, 10), (0, 0, 100, 100)) == 0.5
    assert inside_frac((200, 0, 300, 10), (0, 0, 100, 100)) == 0.0
    assert inside_frac((5, 5, 5, 9), (0, 0, 100, 100)) == 0.0  # zero-area region


def test_vlm_text_maps_orders_and_drops():
    size = (1000, 1000)  # 1 normalized unit = 1 px
    regions = [
        {"bbox": [500, 100, 900, 130], "category": "text", "text": "right"},
        {"bbox": [100, 100, 400, 130], "category": "text", "text": "left"},
        {"bbox": [100, 200, 400, 230], "category": "text", "text": "second line"},
        {"bbox": [100, 10, 400, 30], "category": "header", "text": "HEADER"},
        {"bbox": [100, 300, 400, 330], "category": "text", "text": "other problem"},
        {"bbox": [100, 240, 400, 260], "category": "figure", "text": ""},
        {"bbox": [0, 0, 1000, 1000], "category": "text", "text": "page-wide block"},  # < 50% inside the box
    ]
    assert vlm_text(regions, (50, 50, 950, 280), size) == "left\nright\nsecond line"
    assert vlm_text(regions, (600, 600, 700, 700), size) is None  # nothing maps


def test_pick_sample_stratified_topped_up_deterministic():
    rows = [{"id": f"a{i}", "sem": "S1"} for i in range(30)] + [{"id": f"b{i}", "sem": "S2"} for i in range(3)]
    s = pick_sample(rows, n_total=12, per_sem=5)
    assert len(s) == 12 and sum(r["sem"] == "S2" for r in s) == 3 and sum(r["sem"] == "S1" for r in s) == 9
    assert s == pick_sample(list(reversed(rows)), n_total=12, per_sem=5)
    assert len({r["id"] for r in s}) == 12


def test_x_is_vlm_is_balanced():
    share = sum(x_is_vlm(f"id{i}") for i in range(2000)) / 2000
    assert 0.45 < share < 0.55


def test_parse_verdict_and_outcome_unblind_correctly():
    v = parse_verdict("noise\nRESULT\t3\t1\t1\t0\tX\tX is exact\n")
    assert v == {"faith": [3, 1], "math_ok": ["1", "0"], "winner": "X", "reason": "X is exact"}
    assert parse_verdict("RESULT\t4\t1\t1\t0\tX\tbad") is None and parse_verdict("") is None
    o = outcome(v, vlm_is_x=True)
    assert o["result"] == "win" and o["vlm_faith"] == 3 and o["paddle_faith"] == 1 and o["paddle_math_ok"] == "0"
    o = outcome(v, vlm_is_x=False)
    assert o["result"] == "loss" and o["vlm_faith"] == 1 and o["vlm_math_ok"] == "0"
    assert outcome(parse_verdict("RESULT\t2\t2\tNA\tNA\tTIE\tsame"), True)["result"] == "tie"


def test_tally():
    t = tally(["win"] * 6 + ["tie"] * 3 + ["loss"] * 1)
    assert (t["n"], t["win"], t["tie"], t["loss"]) == (10, 6, 3, 1)
    assert t["win_of_decisive"]["n"] == 7 and t["win_ci95"][0] < 0.6 < t["win_ci95"][1]
    assert tally([])["win_rate"] is None


def test_parse_label_and_side_counts():
    assert parse_label("LABEL\tIDENT\tcoefficients compared") == ("IDENT", "coefficients compared")
    assert parse_label("LABEL\tBOTH\tx") is None
    c = side_counts("IDENT", ["IDENT", "SUMPROD", "NEITHER", "UNCLEAR", "IDENT"])
    assert c == {"same": 2, "other": 1, "neither": 2, "unclear": 1}
    assert side_counts("SUMPROD", ["IDENT"] * 5)["other"] == 5
    pq = [{"R20": c}, {"R20": {"same": 0, "other": 0, "neither": 5, "unclear": 0}}]
    s = summarise(pq, "R20")
    assert s["slots"] == 10 and s["same"] == 2 and s["queries_with_any_same"] == 1 and s["queries_with_any_other"] == 1


def test_sum_and_product_rule_and_ident_keywords():
    import re
    assert sum_and_product_given("$x+y=7, xy=-4$ 일 때") and sum_and_product_given("x-y=3, xy=5")
    assert not sum_and_product_given("x+y=7 일 때 x^2") and not sum_and_product_given("ab=9 이고 a>0")
    assert re.search(KW_IDENT, "x에 대한 향등식일 때") and re.search(KW_IDENT, "모든 x에 대하여 항 상참이")
    assert not re.search(KW_IDENT, "이차방정식의 두 근의 합")
