"""Idea A input repair and final test lists: pure parts, no network."""
import numpy as np

from bank import idea_a_eval as E
from bank import idea_a_repair as R


def _page():
    g = np.full((400, 800), 255, dtype=np.uint8)
    g[100:120, 100:500] = 0  # a text line from x=100 to x=500
    return g


def test_crossings_sees_only_ink_cut_by_the_edge():
    g = _page()
    assert R.crossings(g, (90, 90, 300, 130))["right"] == 20
    assert R.crossings(g, (90, 90, 520, 130)) == {"right": 0, "left": 0, "bottom": 0, "top": 0}


def test_widen_extends_to_the_end_of_the_line():
    assert R.widen(_page(), (90, 90, 300, 130), (0, 0, 800, 400), [])[2] == 500


def test_widen_stops_at_another_problem():
    assert R.widen(_page(), (90, 90, 300, 130), (0, 0, 800, 400), [(350, 80, 600, 140)])[2] <= 350


def test_widen_keeps_the_edge_when_growth_looks_like_a_page_frame():
    g = np.full((900, 800), 255, dtype=np.uint8)
    g[100:800, 200:204] = 0  # a long vertical rule crossing the bottom edge
    assert R.widen(g, (100, 90, 400, 200), (0, 0, 800, 900), [])[3] == 200


def test_widen_crosses_the_gap_between_answer_options():
    g = np.full((400, 900), 255, dtype=np.uint8)
    g[100:120, 100:300] = 0
    g[100:120, 340:400] = 0  # the next option, 40 px away
    assert R.widen(g, (90, 90, 200, 130), (0, 0, 900, 400), [])[2] == 400


def test_parse_page_reply_takes_the_last_line_per_label_and_requires_all():
    t = "note\n[1]\tcut\t-\tbody\n[1]\tcomplete\t-\t-\n[2]\tstem\tdo this\t-"
    got = R.parse(t, 2)
    assert got[1] == {"status": "complete", "stem": "", "body": ""}
    assert got[2]["stem"] == "do this"
    assert R.parse(t, 3) is None


def _r(c, v, rel="apply", z=1):
    return {"cid": c, "verdict": v, "relation": rel, "z_rank": z}


def test_order_scale_follows_the_rule():
    rows = [_r("ok1", "ok", z=1), _r("copy", "exact", "copy", 2), _r("story", "exact", "story", 9), _r("bad", "no", "none", 3)]
    assert E.order_scale(rows, {}) == ["story", "copy", "ok1"]


def test_lists_show_one_problem_per_family_and_at_most_five():
    fam = {"a": "f", "b": "f"}
    assert E.first_per_family(["a", "b", "c", "d", "e", "g", "h"], fam) == ["a", "c", "d", "e", "g"]
