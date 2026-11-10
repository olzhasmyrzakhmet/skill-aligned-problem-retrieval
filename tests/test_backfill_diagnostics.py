"""Protect the offline analysis from optimistic denominators and lost prefixes."""
import pytest

from pilot.backfill_diagnostics import additions, judge_rows, summarise


def test_additions_preserve_order_and_reject_a_changed_production_prefix():
    assert additions({"q": ["a"]}, {"q": ["a", "b", "c"]}) == [("q", "b"), ("q", "c")]
    with pytest.raises(ValueError, match="prefix"):
        additions({"q": ["a"]}, {"q": ["b", "a"]})
    with pytest.raises(ValueError, match="duplicate"):
        additions({"q": ["a"]}, {"q": ["a", "a"]})


def test_judge_rows_keep_template_flags_independent_of_grade(tmp_path):
    (tmp_path / "A.tsv").write_text("p\t3\t0\t0\tgood\nr\t0\t0\t0\twrong\n")
    (tmp_path / "B.tsv").write_text("p\t3\t1\t0\ttemplate\nr\t3\t0\t0\tgood\n")
    (tmp_path / "C.tsv").write_text("r\t2\t0\t0\tadjudicated\n")
    result = judge_rows(tmp_path, [("p", "q", "a"), ("r", "q", "b")])
    assert result[("q", "a")]["category"] == "template"
    assert result[("q", "a")]["gain"] == 0
    assert result[("q", "b")]["final"] == 2
    assert result[("q", "b")]["category"] == "good"


def test_judge_rows_refuse_duplicates_and_missing_judgments(tmp_path):
    (tmp_path / "A.tsv").write_text("p\t2\t0\t0\tx\np\t3\t0\t0\ty\n")
    (tmp_path / "B.tsv").write_text("p\t2\t0\t0\tx\n")
    with pytest.raises(ValueError, match="duplicate"):
        judge_rows(tmp_path, [("p", "q", "a")])
    (tmp_path / "A.tsv").write_text("p\t2\t0\t0\tx\n")
    with pytest.raises(ValueError, match="missing"):
        judge_rows(tmp_path, [("p", "q", "a"), ("absent", "q", "b")])


def test_summary_counts_empty_queries_and_keeps_the_shared_ideal_pool():
    judgments = {
        ("q", "a"): {"category": "good", "gain": 2.0},
        ("q", "b"): {"category": "good", "gain": 3.0},
        ("empty", "c"): {"category": "good", "gain": 3.0},
    }
    result = summarise({"q": ["a"], "empty": []}, judgments)
    assert result["shown"] == 1
    assert result["good_share"] == 1.0
    assert result["good_per_query"] == 0.5
    assert result["empty_queries"] == 1
    # q has gain 2, but IDCG includes the unreturned gain-3 candidate.
    assert result["ndcg"] == pytest.approx(0.5 * 2 / (3 + 2 / 1.584962500721156))
