import numpy as np
import polars as pl
import pytest

from pilot import eval_gold as G
from pilot import gate as GT


def J(rows):
    """rows: (qid, cid, a, b, c, isomorph, copy)"""
    return pl.DataFrame(rows, schema={"qid": pl.String, "cid": pl.String, "a": pl.Float64, "b": pl.Float64, "c": pl.Float64,
                                      "isomorph": pl.Boolean, "copy": pl.Boolean}, orient="row")


def test_final_grade_half_grade_and_third_pass():
    j = G.final_grades(J([("q", "x", 3, 2, None, False, False), ("q", "y", 3, 0, 1, False, False), ("q", "z", 0, 3, 2, False, False)]))
    assert j["final"].to_list() == [2.5, 1.0, 2.0]  # mean; median(3,0,1)=1; median(0,3,2)=2
    with pytest.raises(ValueError, match="third pass"):
        G.final_grades(J([("q", "x", 3, 1, None, False, False)]))
    with pytest.raises(ValueError):
        G.final_grades(J([("q", "x", None, 1, None, False, False)]))


def test_views_copy_and_isomorph():
    j = G.final_grades(J([("q", "iso", 3, 3, None, True, False), ("q", "cp", 3, 3, None, False, True), ("q", "ok", 2, 2, None, False, False)]))
    prim = dict(zip(G.view_gain(j, "primary")["cid"], G.view_gain(j, "primary")["gain"]))
    wi = dict(zip(G.view_gain(j, "with_iso")["cid"], G.view_gain(j, "with_iso")["gain"]))
    assert prim == {"iso": 0.0, "cp": 0.0, "ok": 2.0}
    assert wi == {"iso": 3.0, "cp": 0.0, "ok": 2.0}


def test_evaluate_perfect_and_ideal_pool_uses_all_judged():
    j = G.final_grades(J([("q", "a", 3, 3, None, False, False), ("q", "b", 2, 2, None, False, False), ("q", "c", 0, 0, None, False, False),
                          ("q", "d", 1, 1, None, False, False)]))
    lists = {"S": {"q": ["a", "b", "d", "c"]}, "T": {"q": ["c", "d", "b", "a"]}}
    res, pq = G.evaluate(j, lists, ["q"], star="S", n_boot=200)
    assert res["systems"]["S"]["ndcg_primary"] == pytest.approx(1.0)
    assert res["systems"]["T"]["ndcg_primary"] < 1.0
    assert res["systems"]["S"]["p5_primary"] == pytest.approx(2 / 5)  # a and b relevant (>=2)
    assert res["delta"]["T"]["primary"]["delta"] > 0
    assert res["systems"]["S"]["judged_at5"] == 1.0


def test_isomorph_slot_kept_not_condensed_and_copy_rate():
    j = G.final_grades(J([("q", "iso", 3, 3, None, True, False), ("q", "cp", 3, 3, None, False, True), ("q", "ok", 3, 3, None, False, False)]))
    res, _ = G.evaluate(j, {"S": {"q": ["iso", "cp", "ok"]}}, ["q"], star="S", n_boot=50)
    s = res["systems"]["S"]
    # primary: only 'ok' has gain; ideal is [3,0,0] -> ok at rank 3 gives 1/log2(4) = 0.5
    assert s["ndcg_primary"] == pytest.approx(0.5)
    assert s["ndcg_with_iso"] < 1.0 and s["ndcg_with_iso"] > s["ndcg_primary"]
    assert s["copy_rate_top5"] == pytest.approx(1 / 3) and s["isomorph_rate_top5"] == pytest.approx(1 / 3)


def test_ties_and_identical_systems_give_zero_delta():
    j = G.final_grades(J([("q1", "a", 2, 2, None, False, False), ("q1", "b", 2, 2, None, False, False),
                          ("q2", "a", 3, 3, None, False, False), ("q2", "b", 0, 0, None, False, False)]))
    ls = {"q1": ["a", "b"], "q2": ["a", "b"]}
    res, _ = G.evaluate(j, {"S": ls, "T": dict(ls)}, ["q1", "q2"], star="S", n_boot=100)
    d = res["delta"]["T"]["primary"]
    assert d["delta"] == 0 and d["p_gt0"] == 0.0 and d["ci_lo"] == 0 == d["ci_hi"]


def test_empty_pool_query_scores_zero_and_is_counted():
    j = G.final_grades(J([("q1", "a", 3, 3, None, False, False)]))
    res, pq = G.evaluate(j, {"S": {"q1": ["a"], "q2": ["x"]}}, ["q1", "q2"], star="S", n_boot=50)
    assert res["queries_without_judgments"] == 1
    assert pq.filter(pl.col("qid") == "q2")["ndcg_primary"][0] == 0.0
    assert res["systems"]["S"]["judged_at5"] == pytest.approx(0.5)


def test_seen_unseen_split_masks_candidates():
    j = G.final_grades(J([("q", "s1", 3, 3, None, False, False), ("q", "u1", 3, 3, None, False, False)]))
    res, _ = G.evaluate(j, {"S": {"q": ["s1", "u1"]}, "T": {"q": ["u1", "s1"]}}, ["q"], star="S", seen={"s1"}, n_boot=20)
    assert res["seen_split"]["seen"]["S"]["ndcg_primary"] == pytest.approx(1.0)
    assert res["seen_split"]["unseen"]["T"]["ndcg_primary"] == pytest.approx(1.0)


def test_weighted_kappa():
    assert G.weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == pytest.approx(1.0)
    assert G.weighted_kappa([0, 1, 2, 3], [3, 2, 1, 0]) < 0
    assert G.weighted_kappa([1, 1, 1], [1, 1, 1]) is None
    assert G.weighted_kappa([2.5], [2.5]) is None


def test_spot_check_cap_on_low_kappa_and_flip():
    j = G.final_grades(J([("q", "l1", 3, 3, None, False, False), ("q", "c1", 0, 0, None, False, False),
                          ("q", "l2", 2, 2, None, False, False), ("q", "c2", 1, 1, None, False, False)]))
    lists = {"L_txt": {"q": ["l1", "l2"]}, "C_co": {"q": ["c1", "c2"]}}
    agree = {("q", "l1"): 3, ("q", "c1"): 0, ("q", "l2"): 2, ("q", "c2"): 1}
    r = G.spot_check(agree, j, lists)
    assert r["kappa"] == pytest.approx(1.0) and not r["sign_flip"] and not r["cap_weak_go"]
    flipped = {("q", "l1"): 0, ("q", "c1"): 3, ("q", "l2"): 0, ("q", "c2"): 3}
    r = G.spot_check(flipped, j, lists)
    assert r["sign_flip"] and r["cap_weak_go"] and r["kappa"] < 0.4


def test_gate_rules():
    ok = dict(sc1=True, sc2=True, sc3=True, delta=0.08, p_gt0=0.9, p5_star=0.5, p5_base=0.4)
    assert GT.decide(**ok)["outcome"] == "GO"
    assert GT.decide(**{**ok, "delta": 0.049})["outcome"] == "WEAK_GO"          # SC3 passes, delta in (0, 0.05)
    assert GT.decide(**{**ok, "p5_star": 0.3})["outcome"] == "WEAK_GO"
    assert GT.decide(**{**ok, "sc3": False, "p_gt0": 0.5})["outcome"] == "NO_GO"
    assert GT.decide(**{**ok, "sc3": False})["outcome"] == "WEAK_GO"            # p >= 0.8 rescues without SC3
    assert GT.decide(**{**ok, "sc2": False})["outcome"] == "NO_GO"
    assert GT.decide(**{**ok, "delta": 0.0})["outcome"] == "NO_GO"
    assert GT.decide(**{**ok, "delta": -0.1})["outcome"] == "NO_GO"
    d = GT.decide(**ok, spot={"cap_weak_go": True, "kappa": 0.2, "sign_flip": False})
    assert d["outcome"] == "WEAK_GO" and not d["provisional"]
    assert GT.decide(**ok)["provisional"] is True
    assert GT.decide(**ok, spot={"cap_weak_go": False})["outcome"] == "GO"
    assert GT.decide(**ok, l_status="fail")["outcome"] == "NO_GO"


def test_ship_choice_and_run():
    sysd = {"M_gate": {"ndcg_primary": 0.5}, "F_sol": {"ndcg_primary": 0.6}, "Z_txt": {"ndcg_primary": 0.55}}
    assert GT.ship_choice(sysd)["system"] == "F_sol"
    d = {"delta": 0.1, "p_gt0": 0.95, "ci_lo": 0, "ci_hi": 0.2, "n": 36}
    gold = {"delta": {"C_co": {"primary": d, "with_iso": {**d, "delta": 0.0, "p_gt0": 0.1}}},
            "systems": {"L_txt": {"p5_primary": 0.5, "p5_with_iso": 0.5}, "C_co": {"p5_primary": 0.4, "p5_with_iso": 0.4}, **sysd}}
    r = GT.run(gold, {"sc1": True, "sc2": True, "sc3": True}, {"cap_weak_go": False})
    assert r["outcome"] == "GO" and r["views"]["with_iso"]["outcome"] == "NO_GO" and "ship" not in r
    r = GT.run(gold, {"sc1": True, "sc2": True, "sc3": True, "l_status": "fail"}, None)
    assert r["outcome"] == "NO_GO" and r["ship"]["system"] == "F_sol"
