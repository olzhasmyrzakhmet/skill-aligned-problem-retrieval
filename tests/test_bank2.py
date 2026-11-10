import io

import polars as pl
from PIL import Image

from bank import answer, build_demo, figures, rerank


def test_figure_answer_parsing():
    assert figures.parse_answer("NO_FIGURE") == (False, "")
    assert figures.parse_answer("  `NO_FIGURE`\n") == (False, "")
    assert figures.parse_answer("삼각형 ABC에서 AB=5") == (True, "삼각형 ABC에서 AB=5")
    assert figures.parse_answer("   ") is None  # unusable -> retried


def test_figure_chunks_split_by_count(tmp_path, monkeypatch):
    monkeypatch.setattr(figures, "CROPS", tmp_path)
    monkeypatch.setattr(figures, "MAX_REQ", 2)
    for i in "abcde":
        (tmp_path / f"{i}.webp").write_bytes(b"x" * 10)
    parts = figures.chunks(list("abcde"))
    assert [len(p) for p in parts] == [2, 2, 1] and sum(parts, []) == list("abcde")


def test_rerank_prompt_keeps_rubric_and_adds_idea():
    assert "IDEA<TAB>" in rerank.PROMPT and "3 = same intention AND same decisive technique" in rerank.PROMPT
    p = rerank.build_prompt("Q{x}", ["a", "b"])  # braces in data must not break formatting
    assert "QUERY:\nQ{x}" in p and "CANDIDATE 2:\nb" in p


def test_problem_text_truncates_and_adds_figure():
    t = rerank.problem_text("가" * 2000, "삼각형")
    assert t.startswith("가" * 1200) and t.endswith("[그림] 삼각형") and "가" * 1201 not in t
    assert rerank.problem_text("abc", None) == "abc"


def test_parse_response_valid_and_invalid():
    ok = "IDEA\t근과 계수의 관계\n1\t3\t0\n2\t0\t1\n"
    assert rerank.parse_response(ok, 2) == ("근과 계수의 관계", {1: (3, 0), 2: (0, 1)})
    assert rerank.parse_response("1\t3\t0\n2\t0\t1\n", 2) is None  # no IDEA
    assert rerank.parse_response("IDEA\tx\n1\t3\t0\n", 2) is None  # candidate missing
    assert rerank.parse_response("IDEA\tx\n1\t4\t0\n2\t1\t0\n", 2) is None  # grade out of range
    assert rerank.parse_response("IDEA\tx\n1\t1\t0\n3\t1\t0\n", 2) is None  # number out of range


def test_order_template_last_then_grade_then_zrank():
    c = [{"cid": "a", "z_rank": 1, "grade": 3, "template": 1}, {"cid": "b", "z_rank": 2, "grade": 1, "template": 0},
         {"cid": "c", "z_rank": 3, "grade": 3, "template": 0}, {"cid": "d", "z_rank": 4, "grade": 3, "template": 0}]
    out = rerank.order_candidates(c)
    assert [x["cid"] for x in out] == ["c", "d", "b", "a"] and [x["new_rank"] for x in out] == [1, 2, 3, 4]


def test_projected_cost_scales_with_chars():
    small, big = rerank.projected_usd([1000] * 10), rerank.projected_usd([2000] * 10)
    assert 0 < small < big
    assert rerank.projected_usd([]) == 0


def _rows():
    def r(q, c, z, g, t, n):
        return {"qid": q, "idea": "아이디어", "cid": c, "z_rank": z, "grade": g, "template": t, "new_rank": n}
    return pl.DataFrame([r("q1", "a", 2, 3, 0, 1), r("q1", "b", 1, 2, 0, 2), r("q1", "c", 3, 3, 1, 3), r("q1", "d", 4, 1, 0, 4),
                         r("q2", "e", 1, 1, 0, 1), r("q2", "f", 2, 0, 0, 2),
                         r("q3", "g", 1, 3, 1, 1)])


def test_display_lists_and_no_analog():
    idx = answer.build_index(_rows())
    d = answer.lookup(idx, "q1")
    assert [c["cid"] for c in d["similar"]] == ["a", "b"] and [c["cid"] for c in d["same_template"]] == ["c"]
    assert not d["no_analog"] and d["idea"] == "아이디어"
    assert answer.lookup(idx, "q2") == {"idea": "아이디어", "similar": [], "same_template": [], "no_analog": True}
    only_tpl = answer.lookup(idx, "q3")  # a grade-3 template counts as an analog (literal rule), shown under templates
    assert only_tpl["similar"] == [] and len(only_tpl["same_template"]) == 1 and not only_tpl["no_analog"]
    assert answer.lookup(idx, "missing")["no_analog"] is True  # unknown query: nothing to show


def test_latency_and_percentile():
    assert answer.percentile([1, 2, 3, 4, 100], 50) == 3 and answer.percentile([1], 99) == 1
    idx = answer.build_index(answer.synthetic(200))
    ms = answer.latency_ms(idx)
    assert len(ms) == 200 and answer.percentile(ms, 99) < 100


def test_select_featured_spreads_semesters_and_keeps_no_analog():
    sems = build_demo.SEMESTERS
    disp, sem = {}, {}
    for i in range(60):
        q = f"q{i}"
        sem[q] = sems[i % 6]
        none = i % 6 == 5 and i < 30
        disp[q] = {"idea": "x", "no_analog": none, "same_template": [],
                   "similar": [] if none else [{"cid": f"c{i}", "grade": 3}]}
    have = set(disp) | {f"c{i}" for i in range(60)}
    feat = build_demo.select_featured(disp, sem, have, n=20, n_none=3)
    assert len(feat) == 20 and len(set(feat)) == 20
    assert sum(disp[q]["no_analog"] for q in feat) == 3
    assert len({sem[q] for q in feat if not disp[q]["no_analog"]}) >= 5
    assert build_demo.select_featured(disp, sem, set(), n=20) == []  # no crops -> nothing


def test_shrink_reduces_width_and_pack_keeps_caps():
    buf = io.BytesIO()
    Image.new("RGB", (1200, 300), "white").save(buf, "WEBP")
    out = Image.open(io.BytesIO(build_demo.shrink(buf.getvalue())))
    assert out.size == (build_demo.EMBED_W, 140)
    items = pl.DataFrame({"id": ["q", "a"], "inst": ["i", "i"], "workbookId": ["w", "w"], "majorUnit": ["중1-1", "중1-1"], "minorUnit": ["수", "수"], "number": ["1", "2"],
                          "page": [0, 0], "x1": [0, 0], "y1": [0, 100], "x2": [50, 50], "y2": [90, 190]})
    disp = {"q": {"idea": "x", "no_analog": False, "same_template": [], "similar": [{"cid": "a", "grade": 2}] * 12},
            "a": {"idea": "y", "no_analog": True, "same_template": [], "similar": []}}
    data, pos = build_demo.pack(items, disp, [], {"q": 1500, "a": 1500})
    assert len(data["res"][pos["q"]][1]) == build_demo.CAP_SIMILAR and data["items"][1][8] == 1500


def test_select_featured_figure_quota():
    sems = build_demo.SEMESTERS
    disp = {f"q{i}": {"idea": "x", "no_analog": False, "same_template": [], "similar": [{"cid": f"c{i}", "grade": 3}]} for i in range(60)}
    sem = {q: sems[i % 6] for i, q in enumerate(disp)}
    have = set(disp) | {f"c{i}" for i in range(60)}
    fig = {f"q{i}" for i in range(0, 60, 4)}
    feat = build_demo.select_featured(disp, sem, have, n=20, n_none=0, fig=fig, n_fig=6)
    assert len(feat) == 20 and len(set(feat)) == 20 and sum(q in fig for q in feat) >= 6


def test_pack_clamps_box_flags_figure_and_only_searchable():
    items = pl.DataFrame({"id": ["q", "a", "z"], "inst": ["i"] * 3, "workbookId": ["w"] * 3, "majorUnit": ["중1-1"] * 3, "minorUnit": ["도형", "수", "수"],
                          "number": ["1", "2", "3"], "page": [0] * 3, "x1": [-5, 0, 0], "y1": [0, 0, 0], "x2": [2000, 50, 50], "y2": [900, 90, 90]})
    disp = {"q": {"idea": "x", "no_analog": False, "same_template": [], "similar": [{"cid": "a", "grade": 3}]},
            "a": {"idea": "y", "no_analog": True, "same_template": [], "similar": []}}
    data, pos = build_demo.pack(items, disp, [], {"q": 1500, "a": 1500}, {"q": 800, "a": 800}, {"q"})
    assert "z" not in pos and len(data["items"]) == 2  # "z" has no result rows: not searchable
    assert data["items"][0][4:8] == [0, 0, 1500, 800] and data["items"][0][10] == 1 and data["items"][1][10] == 0
    assert data["units"] == ["도형", "수"]


def test_stats_explains_every_missing_item():
    items = pl.DataFrame({"id": ["a", "b", "c", "d"]})
    qc = pl.DataFrame({"id": ["a", "b", "c", "d"], "page_missing": [False, True, False, False]})
    ocr = pl.DataFrame({"id": ["a", "c", "d"], "n_chars": [50, 3, 40]})
    st = build_demo.stats(items, qc, ocr, {"a": {}, "d": {}})
    assert (st["total"], st["searchable"], st["no_image"], st["short_text"], st["other"]) == (4, 2, 1, 1, 0)
