"""Idea A labeling, pool and training builder: pure parts, no network."""
import numpy as np

from bank import idea_a as I
from bank import idea_a_bank as B
from bank import idea_a_train as T


def test_parse_reply_accepts_literal_tab_and_dash():
    r = I.parse_reply("SKILL<TAB>x\n1<TAB>ok<TAB>apply<TAB>same<TAB>0<TAB>why\n2<TAB>no<TAB>-<TAB>-<TAB>5<TAB>-", 2)
    assert r["rows"][1]["verdict"] == "ok"
    assert r["rows"][2] == {"verdict": "no", "relation": "none", "difficulty": "none", "failed": 5, "reason": "-"}


def test_parse_reply_rejects_bad_or_incomplete():
    assert I.parse_reply("SKILL\tx\n1\tmaybe\tapply\tsame\t0\tr", 1) is None
    assert I.parse_reply("SKILL\tx\n1\tok\tapply\tsame\t0\tr", 2) is None
    assert I.parse_reply("1\tok\tapply\tsame\t0\tr", 1) is None


def test_parse_reply_maps_copied_problem_number_in_order():
    r = I.parse_reply("SKILL\tx\n132\texact\tapply\tslight\t0\tr", 1)
    assert r["rows"][1]["verdict"] == "exact"
    assert I.parse_reply("SKILL\tx\n132\texact\tapply\tslight\t0\tr", 2) is None


def test_parse_reply_rejects_repeated_or_unbound_rows():
    assert I.parse_reply("SKILL\tx\n1\tok\tapply\tsame\t0\tr\n1\tno\tnone\tnone\t5\tr\n2\tok\tapply\tsame\t0\tr", 2) is None
    assert I.parse_reply("SKILL\tx\n7\tok\tapply\tsame\t0\tr\n9\tno\tnone\tnone\t5\tr", 2) is None


def test_parse_reply_with_one_candidate_finds_the_final_lines_among_reasoning():
    t = "The query asks x.\n\nSKILL\tfirst\nCandidate 1 looks close.\nSKILL\tsecond\n1\tno\tnone\tnone\t5\twhy\n1\texact\tapply\tsame\t0\twhy"
    r = I.parse_reply(t, 1)
    assert r["skill"] == "second" and r["rows"][1]["verdict"] == "exact"
    assert I.parse_reply("only reasoning here", 1) is None
    assert I.parse_reply("SKILL\tx\nno row", 1) is None


def test_kappa_known_value():
    assert abs(I.kappa([True, True, False, False], [True, False, False, False]) - 0.5) < 1e-9


def test_eligible_applies_semester_workbook_and_duplicate_filters():
    sems = np.array(["중1-1", "중2-1", "중3-1", "중2-1", "중2-1"])
    same_wb = np.array([False, False, False, True, False])
    same_dup = np.array([False, False, False, False, True])
    assert B.eligible("중2-1", sems, same_wb, same_dup).tolist() == [True, True, False, False, False]


def test_numbers_separate_a_duplicate_from_a_numeric_variant():
    assert B.numbers("2x+3=11") != B.numbers("5x+4=19")
    assert B.numbers("2x+3=11") == B.numbers("2y+3=11")


def _row(q, c, v, rank=1, rel="apply", failed=0):
    return {"qid": q, "cid": c, "z_rank": rank, "verdict": v, "relation": rel, "failed": failed}


def _fam(*ids):
    return {i: "f" + i for i in ids}


def test_examples_pick_lowest_ranked_exact_positive_and_closest_negative():
    fam = _fam("q", "p1", "p2", "n1", "n2")
    rows = [_row("q", "p1", "exact", 1), _row("q", "p2", "exact", 9), _row("q", "n1", "no", 2, "none", 7), _row("q", "n2", "no", 3, "none", 6)]
    out, n = T.examples(rows, set(), fam, set())
    assert out[0]["qid"] == "q" and {e["pos"] for e in out} == {"p1", "p2"}
    first = next(e for e in out if e["pos"] == "p2")
    assert first["neg_a"] == "n1" and first["flag"] == 1
    assert n["q_used"] == 1


def test_examples_exclude_held_and_validation_families_on_every_endpoint():
    fam = _fam("q", "p", "n", "held", "val", "q2")
    rows = [_row("q", "p", "exact"), _row("q", "held", "exact"), _row("q", "val", "exact"), _row("q", "n", "no", 2, "none", 5),
            _row("held", "p", "exact"), _row("held", "n", "no"), _row("val", "p", "exact"), _row("val", "n", "no")]
    out, _ = T.examples(rows, {"fheld"}, fam, {"fval"})
    used = {i for e in out for i in (e["qid"], e["pos"], e["neg_a"], e["neg_b"])}
    assert used == {"q", "p", "n"}


def test_examples_drop_review_and_same_family_pairs():
    fam = {"q": "f", "same": "f", "r": "fr", "n": "fn"}
    rows = [_row("q", "same", "exact"), _row("q", "r", "review"), _row("q", "n", "no", 2, "none", 5)]
    out, n = T.examples(rows, set(), fam, set())
    assert out == [] and n["q_no_pos"] == 1


def test_examples_cap_numeric_copies():
    rows, fam = [], {}
    for k in range(40):
        q, p, ne = f"q{k}", f"p{k}", f"n{k}"
        fam |= _fam(q, p, ne)
        rows += [_row(q, p, "exact", 1, "copy" if k < 30 else "story"), _row(q, ne, "no", 2, "none", 5)]
    out, n = T.examples(rows, set(), fam, set())
    assert sum(e["relation"] == "copy" for e in out) / len(out) <= T.MAX_COPY_SHARE + 1e-9
    assert n["copy_dropped"] > 0
