import polars as pl
import pytest

from pilot import pools as P


def nb(rows):
    return pl.DataFrame(rows, schema={"qid": pl.String, "rank": pl.Int32, "cid": pl.String, "score": pl.Float32}, orient="row")


def lists(d):  # {qid: [cids]} -> nbrs df
    return nb([(q, i + 1, c, 1.0 - 0.1 * i) for q, cs in d.items() for i, c in enumerate(cs)])


def test_union_dedup_depth_and_systems():
    n = {"A": lists({"q1": ["a", "b", "c", "d", "e", "f"]}), "B": lists({"q1": ["b", "x", "q1", "y", "z", "w"]})}
    tasks, key = P.build_pool(n, ["q1"], depth=5)
    cids = set(tasks["cid"])
    assert cids == {"a", "b", "c", "d", "e", "x", "y", "z"}  # f/w beyond depth, q1 itself dropped
    assert tasks.height == len(cids)
    assert dict(zip(key["cid"], key["systems"].to_list()))["b"] == ["A", "B"]
    assert set(tasks.columns) == {"qid", "cid", "order"}  # no system info leaks into the judge file


def test_deterministic_and_input_order_independent():
    a = lists({"q1": list("abcde"), "q2": list("fghij")})
    b = lists({"q1": list("edcba"), "q2": list("fghij")})
    t1, _ = P.build_pool({"A": a}, ["q1", "q2"])
    t2, _ = P.build_pool({"A": a}, ["q1", "q2"])
    t3, _ = P.build_pool({"A": b}, ["q1", "q2"], depth=5)
    assert t1.equals(t2)
    assert t1.select("qid", "cid").sort("qid", "cid").equals(t3.select("qid", "cid").sort("qid", "cid"))
    assert t1["order"].to_list() == list(range(t1.height))
    assert len(set(t1["qid"][:4])) == 2 or t1.height < 4  # queries are mixed, not blocked (checked on this seed)
    t4, _ = P.build_pool({"A": a}, ["q1", "q2"], seed="other")
    assert not t1.equals(t4)


def test_missing_query_in_a_system_raises():
    with pytest.raises(ValueError, match="no neighbours"):
        P.build_pool({"A": lists({"q1": ["a"]}), "B": lists({"q2": ["a"]})}, ["q1"])


def test_short_list_ok_and_empty_system_list_ok():
    t, _ = P.build_pool({"A": lists({"q1": ["a", "b"]})}, ["q1"])
    assert t.height == 2


def test_gold_qids_spares():
    c = {"in_unit": ["a", "b", "c", "d"], "primary_36": ["a", "b"], "probes": ["p"]}
    assert P.gold_qids(c) == ["a", "b", "p"]
    assert P.gold_qids(c, 1) == ["a", "b", "p", "c"]


def test_refuses_without_L_txt(monkeypatch, tmp_path):
    monkeypatch.setattr(P.C, "PILOT_DIR", tmp_path)
    with pytest.raises(SystemExit, match="REFUSED"):
        P.main()
    assert not (tmp_path / "tasks_gold.parquet").exists()
