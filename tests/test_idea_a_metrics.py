"""Hand-checked Idea A section 6.8 examples; no model or network calls."""

import importlib
import math
import random

import numpy as np
import pytest


def evaluate(*args, **kwargs):
    return importlib.import_module("bank.idea_a_metrics").evaluate_systems(
        *args, n_bootstrap=kwargs.pop("n_bootstrap", 200), **kwargs
    )


def label(verdict="точно", relation="другое применение"):
    return {"verdict": verdict, "relation": relation}


def test_shared_ideal_linear_gains_and_all_predeclared_queries():
    # Own-list IDCG would give the short baseline 1.0; the shared IDCG is 2+1/log2(3).
    out = evaluate(
        ["q", "empty"],
        {"baseline": {"q": ["b"], "empty": []},
         "candidate": {"q": ["a", "b", "c"], "empty": []}},
        {("q", "a"): label(), ("q", "b"): label("допустимо", "числовая копия"),
         ("q", "c"): label("нет")},
    )
    ideal = 2 + 1 / math.log2(3)
    b = out["systems"]["baseline"]
    c = out["systems"]["candidate"]
    assert out["shared_ideals"]["q"]["idcg_at_5"] == pytest.approx(ideal)
    assert b["per_query"]["q"]["ndcg_at_5"] == pytest.approx(1 / ideal)
    assert c["per_query"]["q"]["ndcg_at_5"] == 1.0
    assert c["aggregate"]["mean_yes_at_5"] == 1.0
    assert c["aggregate"]["mean_noncopy_yes_at_5"] == 0.5
    assert c["aggregate"]["wrong_fraction"] == pytest.approx(1 / 3)
    assert c["aggregate"]["coverage"] == 0.5
    assert c["aggregate"]["ndcg_at_5"] == 0.5
    assert c["aggregate"]["query_count"] == 2
    assert c["aggregate"]["shown_count"] == 3
    assert c["aggregate"]["numerical_copy_count"] == 1
    assert c["per_query"]["empty"]["shown_count"] == 0


def test_all_empty_is_zero_with_explicit_denominators():
    out = evaluate(["q"], {"baseline": {"q": []}, "candidate": {"q": []}}, {})
    for system in out["systems"].values():
        agg = system["aggregate"]
        assert agg["shown_count"] == agg["wrong_count"] == 0
        for metric in ("mean_yes_at_5", "mean_noncopy_yes_at_5", "wrong_fraction", "coverage", "ndcg_at_5"):
            assert agg[metric] == 0
            assert out["comparison"]["metrics"][metric] == {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    assert not out["comparison"]["quality_gate"]["passes_metric_gates"]


def test_top5_is_frozen_without_backfill_or_judging_rank6():
    ids = ["a", "b", "c", "d", "e", "sixth"]
    out = evaluate(["q"], {"baseline": {"q": []}, "candidate": {"q": ids}},
                   {("q", cid): label("нет") for cid in ids[:5]})
    assert out["systems"]["candidate"]["aggregate"]["shown_count"] == 5
    assert out["systems"]["candidate"]["aggregate"]["mean_yes_at_5"] == 0
    assert out["shared_ideals"]["q"]["candidate_ids"] == ids[:5]


def test_directed_labels_are_not_inferred_from_reverse_pair():
    rankings = {"baseline": {"q": []}, "candidate": {"q": ["a"]}}
    with pytest.raises(ValueError, match="judgement"):
        evaluate(["q"], rankings, {("a", "q"): label()})
    out = evaluate(["q", "a"],
                   {"baseline": {"q": ["a"], "a": ["q"]},
                    "candidate": {"q": ["a"], "a": ["q"]}},
                   {("q", "a"): label(), ("a", "q"): label("нет")})
    assert out["systems"]["baseline"]["per_query"]["a"]["mean_yes_at_5"] == 0
    assert out["systems"]["baseline"]["per_query"]["q"]["mean_yes_at_5"] == 1


@pytest.mark.parametrize("bad", [None, {}, label("разбор"), label("unknown"),
                                      label("точно", "unknown"), {"verdict": "точно"}])
def test_missing_unknown_and_unresolved_pool_judgements_fail(bad):
    # Even baseline-only results affect the shared ideal and must be resolved.
    with pytest.raises(ValueError):
        evaluate(["q"], {"baseline": {"q": ["a"]}, "candidate": {"q": []}},
                 {} if bad is None else {("q", "a"): bad})


@pytest.mark.parametrize("ids", [["q"], ["a", "a"]])
def test_self_or_duplicate_ids_rejected_instead_of_counted(ids):
    with pytest.raises(ValueError):
        evaluate(["q"], {"baseline": {"q": []}, "candidate": {"q": ids}},
                 {("q", "a"): label(), ("q", "q"): label()})


@pytest.mark.parametrize("groups,ids", [
    ({"q": "g", "a": "g"}, ["a"]),
    ({"q": "q", "a": "g", "b": "g"}, ["a", "b"]),
    ({"q": "q"}, ["a"]),
])
def test_canonical_groups_detect_duplicate_tasks_and_require_complete_map(groups, ids):
    with pytest.raises(ValueError):
        evaluate(["q"], {"baseline": {"q": []}, "candidate": {"q": ids}},
                 {("q", cid): label() for cid in ids}, canonical_groups=groups)


def test_shared_pool_deduplicates_same_task_across_systems():
    out = evaluate(["q"], {"baseline": {"q": ["a"]}, "candidate": {"q": ["b"]}},
                   {("q", "a"): label(), ("q", "b"): label()},
                   canonical_groups={"q": "q", "a": "same", "b": "same"})
    assert out["shared_ideals"]["q"]["idcg_at_5"] == 2
    assert out["systems"]["baseline"]["aggregate"]["ndcg_at_5"] == 1
    with pytest.raises(ValueError, match="conflicting"):
        evaluate(["q"], {"baseline": {"q": ["a"]}, "candidate": {"q": ["b"]}},
                 {("q", "a"): label(), ("q", "b"): label("нет")},
                 canonical_groups={"q": "q", "a": "same", "b": "same"})


@pytest.mark.parametrize("queries,rankings,kwargs", [
    ([], {"baseline": {}, "candidate": {}}, {}),
    (["q", "q"], {"baseline": {"q": []}, "candidate": {"q": []}}, {}),
    (["q"], {"baseline": {}, "candidate": {"q": []}}, {}),
    (["q"], {"baseline": {"q": []}, "candidate": {"q": [], "extra": []}}, {}),
    (["q"], {"baseline": {"q": []}, "candidate": {"q": "abc"}}, {}),
    (["q"], {"baseline": {"q": []}, "candidate": {"q": []}}, {"n_bootstrap": 0}),
    (["q"], {"baseline": {"q": []}, "candidate": {"q": []}}, {"confidence": 1}),
])
def test_malformed_evaluation_contract_rejected(queries, rankings, kwargs):
    with pytest.raises(ValueError):
        evaluate(queries, rankings, {}, **kwargs)


def test_bootstrap_pairs_all_queries_and_recomputes_global_error_ratio():
    # Query 1: baseline 1/1 wrong, candidate 1/5 wrong. Query 2: baseline 0/5,
    # candidate 0/1. Global delta is 0, whereas averaging query error deltas is -.4.
    rankings = {
        "baseline": {"q1": ["a"], "q2": ["b", "c", "d", "e", "f"], "empty": []},
        "candidate": {"q1": ["a", "g", "h", "i", "j"], "q2": ["b"], "empty": []},
    }
    judgements = {(q, cid): label("нет" if cid == "a" else "точно")
                  for system in rankings.values() for q, ids in system.items() for cid in ids}
    out = evaluate(["q1", "q2", "empty"], rankings, judgements,
                   n_bootstrap=31, seed=17, confidence=0.8)
    assert out == evaluate(["q1", "q2", "empty"], rankings, judgements,
                           n_bootstrap=31, seed=17, confidence=0.8)
    metrics = out["comparison"]["metrics"]
    assert metrics["wrong_fraction"]["delta"] == 0
    assert metrics["mean_yes_at_5"]["delta"] == 0
    # Independent oracle resamples whole query blocks with the same draws for every metric.
    # Tuples are (shown, wrong, yes, ndcg), independently hand derived.
    ideal1 = sum(2 / math.log2(r + 2) for r in range(4))
    c_ndcg1 = sum(2 / math.log2(r + 2) for r in range(1, 5)) / ideal1
    rows_b = [(1, 1, 0, 0), (5, 0, 5, 1), (0, 0, 0, 0)]
    rows_c = [(5, 1, 4, c_ndcg1), (1, 0, 1, 2 / sum(2 / math.log2(r + 2) for r in range(5))), (0, 0, 0, 0)]
    samples = {name: [] for name in metrics}
    rng = random.Random(17)
    for _ in range(31):
        indices = rng.choices(range(3), k=3)
        values = []
        for rows in (rows_b, rows_c):
            selected = [rows[i] for i in indices]
            shown = sum(row[0] for row in selected)
            values.append({"mean_yes_at_5": sum(row[2] for row in selected) / 3,
                           "mean_noncopy_yes_at_5": sum(row[2] for row in selected) / 3,
                           "wrong_fraction": sum(row[1] for row in selected) / shown if shown else 0,
                           "coverage": sum(row[2] > 0 for row in selected) / 3,
                           "ndcg_at_5": sum(row[3] for row in selected) / 3})
        for name in samples:
            samples[name].append(values[1][name] - values[0][name])
    for name, draws in samples.items():
        low, high = np.quantile(draws, [0.1, 0.9])
        assert metrics[name]["ci_low"] == pytest.approx(low)
        assert metrics[name]["ci_high"] == pytest.approx(high)


def test_quality_gate_uses_candidate_minus_baseline_and_declared_thresholds():
    out = evaluate(["q"], {"baseline": {"q": ["bad"]}, "candidate": {"q": ["good"]}},
                   {("q", "bad"): label("нет"), ("q", "good"): label()})
    gate = out["comparison"]["quality_gate"]
    assert gate["passes_metric_gates"] is True
    assert gate["main_ci_low_gt_zero"] is True
    assert gate["wrong_ci_high_le_0_05"] is True
    assert gate["coverage_ci_low_ge_minus_0_05"] is True
    assert gate["copy_share_cap"] is None


def test_order_change_affects_ndcg_without_claiming_more_yes():
    out = evaluate(["q"],
                   {"baseline": {"q": ["bad", "ok", "good"]},
                    "candidate": {"q": ["good", "ok", "bad"]}},
                   {("q", "bad"): label("нет"), ("q", "ok"): label("допустимо"),
                    ("q", "good"): label()})
    comparisons = out["comparison"]["metrics"]
    assert comparisons["mean_yes_at_5"]["delta"] == 0
    assert comparisons["ndcg_at_5"]["delta"] == pytest.approx(1 / (2 + 1 / math.log2(3)))
    assert out["comparison"]["quality_gate"]["main_ci_low_gt_zero"] is False


def test_improving_yes_count_cannot_bypass_error_constraint():
    out = evaluate(["q"],
                   {"baseline": {"q": ["a"]}, "candidate": {"q": ["a", "b", "bad"]}},
                   {("q", "a"): label(), ("q", "b"): label(), ("q", "bad"): label("нет")})
    gate = out["comparison"]["quality_gate"]
    assert gate["main_ci_low_gt_zero"] is True
    assert gate["wrong_ci_high_le_0_05"] is False
    assert gate["passes_metric_gates"] is False


@pytest.mark.parametrize("kwargs", [{"seed": True}, {"n_bootstrap": True},
                                   {"confidence": float("nan")}, {"confidence": True},
                                   {"baseline": "candidate"}, {"canonical_groups": []}])
def test_malformed_comparison_options_fail(kwargs):
    with pytest.raises(ValueError):
        evaluate(["q"], {"baseline": {"q": []}, "candidate": {"q": []}}, {}, **kwargs)


def test_duplicate_query_groups_rejected_before_bootstrap():
    with pytest.raises(ValueError, match="queries"):
        evaluate(["q", "copy_q"],
                 {"baseline": {"q": [], "copy_q": []}, "candidate": {"q": [], "copy_q": []}},
                 {}, canonical_groups={"q": "one", "copy_q": "one"})


def test_missing_relation_for_negative_does_not_invent_numerical_copy():
    out = evaluate(["q"], {"baseline": {"q": ["bad"]}, "candidate": {"q": []}},
                   {("q", "bad"): {"verdict": "нет"}})
    assert out["systems"]["baseline"]["aggregate"]["wrong_count"] == 1
    assert out["systems"]["baseline"]["aggregate"]["numerical_copy_count"] == 0


def test_diagnostic_confidence_cannot_authorize_contract_acceptance():
    out = evaluate(["q"], {"baseline": {"q": ["bad"]}, "candidate": {"q": ["good"]}},
                   {("q", "bad"): label("нет"), ("q", "good"): label()}, confidence=0.5)
    assert out["comparison"]["metrics"]["mean_yes_at_5"]["ci_low"] == 1
    assert out["comparison"]["quality_gate"]["passes_metric_gates"] is False


def test_unscored_tail_does_not_invalidate_fixed_top5():
    out = evaluate(["q"], {"baseline": {"q": []},
                           "candidate": {"q": ["a", "b", "c", "d", "e", None]}},
                   {("q", cid): label() for cid in ["a", "b", "c", "d", "e"]})
    assert out["systems"]["candidate"]["aggregate"]["mean_yes_at_5"] == 5


def test_exact_coverage_margin_is_not_rejected_by_float_roundoff():
    queries = [f'q{i}' for i in range(60)]
    base = {q: ['a'] for q in queries}
    cand = {q: ['a', 'b'] for q in queries}
    cand[queries[-1]] = []
    out = evaluate(queries, {'baseline': base, 'candidate': cand},
                   {(q, c): label() for q in queries for c in ['a', 'b']},
                   n_bootstrap=1000, seed=0)
    assert out['comparison']['metrics']['coverage']['ci_low'] == pytest.approx(-0.05)
    assert out['comparison']['quality_gate']['coverage_ci_low_ge_minus_0_05'] is True
