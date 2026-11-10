import pytest

from bank import improve as I
from bank import eval as E


def test_pick_fresh_excludes_old_queries_and_is_even():
    sem = {f"i{k}": E.SEMESTERS[k % 6] for k in range(900)}
    usable = set(sem)
    old = set(E.choose_queries(sem, usable))  # prefix bank-eval
    fresh = I.pick_fresh(sem, usable, old)
    assert len(fresh) == 40 and not set(fresh) & old
    assert fresh == I.pick_fresh(sem, usable, old)
    assert sorted(sum(sem[q] == s for q in fresh) for s in E.SEMESTERS) == [6, 6, 7, 7, 7, 7]


def test_pick_extra_respects_taken_and_count():
    pool = {f"q{k}" for k in range(300)}
    taken = {f"q{k}" for k in range(100)}
    ex = I.pick_extra(pool, taken, 160)
    assert len(ex) == 160 and not set(ex) & taken
    assert len(I.pick_extra(pool, taken, 500)) == 200  # fewer available than asked


def test_nt_params_are_the_specified_ones():
    p = I.nt_params("x")
    assert p["thinking"] == {"type": "disabled"} and p["output_config"] == {"effort": "low"}
    assert p["max_tokens"] == 2000 and p["model"] == "claude-haiku-5-5"


def test_nt_rule_edges():
    assert I.nt_rule(-0.02, -0.08, 0.0005)["adopt"]
    assert not I.nt_rule(-0.0201, -0.05, 0.0005)["adopt"]
    assert not I.nt_rule(0.0, -0.0801, 0.0005)["adopt"]
    r = I.nt_rule(0.0, 0.0, 0.000689)
    assert r["cost_ok"] and r["krw_per_problem"] == pytest.approx(0.99905, abs=1e-4)
    assert not I.nt_rule(0.0, 0.0, 0.00069)["cost_ok"]  # 1.0005 KRW is not under 1
    assert not I.nt_rule(0.0, 0.0, 0.0007)["cost_ok"]  # 1.015 KRW at 1450


def test_t2_rule_edges_and_none():
    assert I.t2_rule(0.60, 0.70)["adopt"]
    assert not I.t2_rule(0.599, 0.9)["adopt"]
    assert not I.t2_rule(0.9, 0.699)["adopt"]
    assert not I.t2_rule(None, None)["adopt"]


def test_parse_t2_requires_every_candidate_once():
    assert I.parse_t2("1\t1\n2\t0\n3\t0", 3) == [1, 0, 0]
    assert I.parse_t2("1\t1\n2\t0", 3) is None
    assert I.parse_t2("1\t2\n2\t0\n3\t0", 3) is None  # flag must be 0/1
    assert I.parse_t2("sure\n1 0\n2 1", 2) == [0, 1]
    assert I.parse_t2("1\t1\n1\t0\n2\t1", 2) == [1, 1]  # the first line for a number wins


def test_t2_prompt_fills_query_and_numbered_candidates():
    p = I.t2_prompt("QQ", ["aa", "bb"])
    assert "QUERY:\nQQ" in p and "CANDIDATE 1:\naa" in p and "CANDIDATE 2:\nbb" in p and "{" not in p.replace("{q}", "")


def test_normalise_tabs_and_reply_validity():
    from bank import rerank
    body = "IDEA<TAB>idea\n" + "\n".join(f"{i}<TAB>1<TAB>0" for i in range(1, 4))
    assert not I.reply_valid(body, "end_turn", 3, False)
    assert I.reply_valid(body, "end_turn", 3, True)
    assert not I.reply_valid(body, "max_tokens", 3, True)
    assert not I.reply_valid("", "end_turn", 3, True)
    assert I.reply_valid("IDEA\tx\n" + "\n".join(f"{i}\t2\t0" for i in range(1, 4)), "end_turn", 3, False)
    assert I.normalise_tabs("a<TAB>b") == "a\tb" and rerank.parse_response(I.normalise_tabs(body), 3) is not None


def test_frozen_prompt_matches_module_text_when_present():
    if I.T2_PROMPT_FILE.exists():
        assert I.load_frozen_t2() == I.T2_PROMPT


def test_flags_vs_judges_counts_invalid_as_unflagged():
    m = I.flags_vs_judges([(True, True), (True, False), (None, True), (False, False)])
    assert m["recall"] == pytest.approx(1 / 2) and m["precision"] == pytest.approx(1 / 2) and m["invalid_replies"] == 1


def test_project_t2_cost_linear_fit_and_batch_half_of_list():
    r = I.project_t2_cost([2, 4, 6], [1000, 2000, 3000], [20, 40, 60], 1000, 5.0)
    assert r["tokens_in_per_query_at_mean_len"] == pytest.approx(2500) and r["tokens_out_per_query_at_mean_len"] == pytest.approx(50)
    assert r["usd_per_query_batch"] == pytest.approx(r["usd_per_query_list"] / 2)
    assert r["usd_bank_list"] == pytest.approx(r["usd_per_query_list"] * 1000)
    assert I.project_t2_cost([3, 3], [900, 1100], [10, 10], 10, 3.0)["tokens_in_per_query_at_mean_len"] == pytest.approx(1000)  # constant n: mean
