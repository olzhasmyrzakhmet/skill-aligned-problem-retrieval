from pilot.check_judgments import check
from pilot.judge_api import jobs, parse_output


def test_parse_output_drops_noise():
    text = "```\nPabc123\t3\t0\t0\tSame idea\nsome prose\nAdef456\t1\t1\t0\tOther\n```\nPbad\t9\t0\t0\tgrade out of range"
    assert [ln.split("\t")[0] for ln in parse_output(text)] == ["Pabc123", "Adef456"]


def test_check_reports_missing_and_unknown(tmp_path):
    f = tmp_path / "x.tsv"
    f.write_text("Pa1\t2\t0\t0\treason\nPcc\t1\t0\t0\treason\n", encoding="utf-8")
    errs = check(f, ["Pa1", "Pb2"])
    assert "1 pairs missing" in errs and "1 unknown pairs" in errs
    assert check(tmp_path / "none.tsv", ["Pa1"]) == ["missing"]


def test_jobs_are_unique_and_do_not_touch_agent_outputs():
    j = jobs()
    assert len({x["id"] for x in j}) == len(j) == 16 + 5 + 2 + 2
    done = {f"judgments_{d}/g{i:02d}.tsv" for d in "AB" for i in list(range(1, 16)) + [24]}
    assert not any(str(x["out"]).replace("\\", "/").endswith(tuple(done)) for x in j)
