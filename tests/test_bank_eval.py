import polars as pl
import pytest

from bank import eval as E
from bank.kjob_bank import zfig_text
from bank.zfig_finish import analog_recall


def test_choose_queries_even_deterministic_and_usable_only():
    sem = {f"i{k}": E.SEMESTERS[k % 6] for k in range(600)}
    usable = {i for k, i in enumerate(sem) if k % 7}
    a = E.choose_queries(sem, usable)
    assert a == E.choose_queries(sem, usable) and len(a) == 40 and set(a) <= usable
    counts = sorted(sum(sem[q] == s for q in a) for s in E.SEMESTERS)
    assert counts == [6, 6, 7, 7, 7, 7]
    # a semester with too few usable items just gives what it has
    few = E.choose_queries(sem, {i for i in usable if sem[i] != "중1-1"} | {"i0"})
    assert sum(sem[q] == "중1-1" for q in few) <= 1


def test_final_grade_mean_median_and_missing_third_pass():
    assert E.final_grade(2, 3, None) == 2.5
    assert E.final_grade(0, 3, 1) == 1.0
    assert E.final_grade(3, 1, 2) == 2.0
    with pytest.raises(ValueError):
        E.final_grade(0, 2, None)


def _rr():
    rows = []
    # z_rank 1..6; grades; template; new_rank puts the template last
    spec = [(1, 3, 1), (2, 3, 0), (3, 2, 0), (4, 1, 0), (5, 0, 0), (6, 3, 0)]
    cands = [{"cid": f"c{z}", "z_rank": z, "grade": g, "template": t} for z, g, t in spec]
    from bank.rerank import order_candidates
    for c in order_candidates(cands):
        rows.append({"qid": "q", "idea": "x", **c})
    return pl.DataFrame(rows)


def test_system_lists_orders():
    ls = E.system_lists(_rr(), ["q"])
    assert ls["Z_txt"]["q"] == ["c1", "c2", "c3", "c4", "c5"]
    assert ls["R20"]["q"] == ["c2", "c6", "c3", "c4", "c5"]  # template c1 demoted out of the top 5
    assert ls["R20_nodemote"]["q"] == ["c1", "c2", "c6", "c3", "c4"]  # grade then z_rank, template not demoted


def test_pairs_of_union_is_deduplicated_and_blind_ids():
    p = E.pairs_of({"a": {"q": ["c1", "c2"]}, "b": {"q": ["c2", "c3"]}})
    assert sorted((q, c) for _, q, c in p) == [("q", "c1"), ("q", "c2"), ("q", "c3")]
    assert len({x[0] for x in p}) == 3 and all(x[0].startswith("P") for x in p)


def test_returned_set_only_similar_non_template_capped():
    rows = _rr().to_dicts()
    assert E.returned_set(rows) == ["c2", "c6", "c3"]  # grade>=2, not template, new_rank order
    assert E.returned_set(rows, cap=2) == ["c2", "c6"]


def test_precision_counts_and_empty_queries():
    final = {("q1", "a"): 3.0, ("q1", "b"): 1.5, ("q2", "c"): 2.0}
    p = E.precision({"q1": ["a", "b"], "q2": ["c"], "q3": []}, final)
    assert p["pooled"] == pytest.approx(2 / 3) and p["per_query_mean"] == pytest.approx(0.75)
    assert p["n_returned"] == 3 and p["empty"] == 1
    assert E.precision({"q": []}, {})["pooled"] is None


def test_flag_metrics_precision_recall():
    m = E.flag_metrics([(True, True), (True, False), (False, True), (False, False), (False, False)])
    assert (m["precision"], m["recall"], m["both"]) == (0.5, 0.5, 1)
    assert E.flag_metrics([(False, False)])["precision"] is None


def test_overlap5():
    a = {"q1": list("abcde"), "q2": list("abcde")}
    b = {"q1": list("abcde"), "q2": list("vwxyz"), "q3": list("abcde")}
    assert E.overlap5(a, b) == pytest.approx(0.5)


def test_check_line_and_idea_validation():
    ok = "P0a1b2c3d\t2\t0\t0\tsame idea"
    assert E.check_line("```\n" + ok + "\n```", "P0a1b2c3d") == ok
    assert E.check_line(ok + "\n" + ok, "P0a1b2c3d") is None  # two lines
    assert E.check_line(ok, "Pffffffff") is None  # other id
    assert E.check_line("P0a1b2c3d\t5\t0\t0\tbad grade", "P0a1b2c3d") is None
    assert E.check_idea("partly\tstep missing") == "partly\tstep missing"
    assert E.check_idea("maybe\tx") is None


def test_single_packet_blind_and_uses_main_header():
    t = E.single_packet("P12345678", "문제 A", "문제 B")
    assert "Write exactly 1 lines" in t and "문제 A" in t and "## P12345678" in t
    assert "Z_txt" not in t and "R20" not in t


def test_zfig_text_and_analog_recall():
    assert zfig_text("문제", "삼각형") == "문제\n[그림] 삼각형"
    r = analog_recall({"q1": {"a", "b"}, "q2": {"c"}, "q3": set()}, {"q1": ["a", "x"], "q2": ["y"]}, 2)
    assert r["pooled"] == pytest.approx(1 / 3) and r["per_query_mean"] == pytest.approx(0.25) and r["queries"] == 2


def test_lenient_line_replaces_mangled_id_only_when_judgment_shaped():
    txt = "reasoning...\n\npcfa3e0f3\t2\t0\t0\tBoth find the block."
    assert E.lenient_line(txt, "Pcfa3e0f3") == "Pcfa3e0f3\t2\t0\t0\tBoth find the block."
    assert E.lenient_line("grade 3 because\nno tab line", "P1") is None
    assert E.lenient_line("x\t5\t0\t0\tbad grade", "P1") is None
