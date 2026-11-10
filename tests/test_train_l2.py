import importlib.util
import json
import math
from pathlib import Path

import pytest

from bank import train_l2 as T

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("l2train", ROOT / "bank" / "kernels" / "l2train.py")
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)


def row(cid, grade, template=0, z=1):
    return {"cid": cid, "grade": grade, "template": template, "z_rank": z}


def test_role_rows_drops_excluded_and_unusable_ids():
    rows = [row("a", 3), row("b", 2), row("c", 0, 1), row("d", 1), row("e", 3), row("f", 2, 1)]
    roles = T.role_rows(rows, bad={"a"}, ok_text={"b", "c", "d", "e", "f"})
    assert roles["pos"] == ["e", "b"]          # 'a' excluded; grade-3 first
    assert roles["hard"] == ["f", "c"] or sorted(roles["hard"]) == ["c", "f"]
    assert roles["soft"] == ["d"]              # template rows are never soft negatives
    assert "a" not in sum(roles.values(), [])


def test_make_example_needs_positive_and_two_negatives():
    assert T.make_example("q", {"pos": [], "hard": ["h"], "soft": ["s"]}) is None
    assert T.make_example("q", {"pos": ["p"], "hard": [], "soft": ["s"]}) is None       # only one negative
    ex = T.make_example("q", {"pos": ["p"], "hard": ["h"], "soft": ["s"]})
    assert (ex["neg_a"], ex["neg_b"], ex["tmpl_a"]) == ("h", "s", 1)
    ex = T.make_example("q", {"pos": ["p"], "hard": [], "soft": ["s1", "s2"]})
    assert (ex["neg_a"], ex["neg_b"], ex["tmpl_a"]) == ("s1", "s2", 0)
    ex = T.make_example("q", {"pos": ["p"], "hard": ["h1", "h2"], "soft": []})          # two templates are still two negatives
    assert (ex["neg_a"], ex["neg_b"]) == ("h1", "h2")


def test_pick_balanced_round_robin_over_semesters():
    sem = {f"q{i}": T.ev.SEMESTERS[i % 6] for i in range(60)}
    cands = [{"qid": q} for q in sem]
    out = T.pick_balanced(cands, sem, 12)
    assert len(out) == 12
    assert {sem[c["qid"]] for c in out} == set(T.ev.SEMESTERS)
    assert all(sum(sem[c["qid"]] == s for c in out) == 2 for s in T.ev.SEMESTERS)
    assert T.pick_balanced(cands, sem, 12) == out        # deterministic


def test_parse_verify_by_position_and_literal_tab_tag():
    assert T.parse_verify("IDEA\tx\n1\t2\t0\n2\t3\t1\n3\t0\t0") == {1: (2, 0), 2: (3, 1), 3: (0, 0)}
    assert T.parse_verify("IDEA<TAB>x\n175<TAB>0<TAB>0\n170<TAB>3<TAB>1\n164<TAB>1<TAB>0") == {1: (0, 0), 2: (3, 1), 3: (1, 0)}   # mangled numbers
    assert T.parse_verify("IDEA\tx\n1\t2\t0\n2\t3\t1") is None                                                                      # a line missing
    assert T.parse_verify("no lines") is None


def test_passes_roles():
    assert T.passes("pos", 2, 0) and T.passes("pos", 3, 0)
    assert not T.passes("pos", 3, 1) and not T.passes("pos", 1, 0)    # a template or grade <= 1 is not a positive
    assert T.passes("neg", 3, 1) and T.passes("neg", 0, 0) and T.passes("neg", 1, 0)
    assert not T.passes("neg", 2, 0) and not T.passes("neg", 3, 0)    # a good transfer problem must not be used as a negative


def test_shown_order_is_a_permutation_independent_of_role():
    seen = set()
    for q in (f"q{i}" for i in range(40)):
        o = T.shown_order({"qid": q})
        assert sorted(o) == ["neg_a", "neg_b", "pos"]
        seen.add(o[0])
    assert len(seen) == 3                                            # the positive is not always shown first


def test_excluded_ids_hold_for_the_built_examples():
    p = T.L2 / "examples.json"
    if not p.exists():
        pytest.skip("examples not built")
    import polars as pl
    items = pl.read_parquet(T.BANK / "items.parquet")
    excl = T.excluded_items(items)
    ex = json.loads(p.read_text(encoding="utf-8"))
    used = {x for e in ex["train"] for x in (e["qid"], e["pos"], e["neg_a"], e["neg_b"])}
    assert not used & excl
    assert not used & T.eval6_ids()
    assert not used & set(json.loads((T.EVAL5 / "queries.json").read_text(encoding="utf-8"))["queries"])
    wb = dict(items.select("id", "workbookId").iter_rows())
    res = T.reserved_workbooks(items["workbookId"].to_list())
    assert not {wb[i] for i in used} & res


def test_eval5_queries_are_in_reserved_workbooks_and_fresh():
    import polars as pl
    items = pl.read_parquet(T.BANK / "items.parquet")
    wb = dict(items.select("id", "workbookId").iter_rows())
    res = T.reserved_workbooks(items["workbookId"].to_list())
    qs = json.loads((T.EVAL5 / "queries.json").read_text(encoding="utf-8"))["queries"]
    assert len(qs) == 40 and len(set(qs)) == 40
    assert all(wb[q] in res for q in qs)
    assert not set(qs) & T.old_query_ids()


def test_loss_hinge_only_on_flagged_rows():
    import torch
    a = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), dim=-1)
    p = torch.nn.functional.normalize(torch.tensor([[0.9, 0.1], [0.1, 0.9]]), dim=-1)
    na = p.clone()                                   # the template is as close as the positive: gap 0 -> hinge = margin
    nb = torch.nn.functional.normalize(torch.tensor([[-1.0, 0.0], [0.0, -1.0]]), dim=-1)
    _, _, h1 = K.l2_loss(a, p, na, nb, torch.tensor([1.0, 1.0]), margin=0.1)
    _, _, h0 = K.l2_loss(a, p, na, nb, torch.tensor([0.0, 0.0]), margin=0.1)
    assert h1.item() == pytest.approx(0.1, abs=1e-5)
    assert h0.item() == 0.0
    na_far = nb
    _, _, h2 = K.l2_loss(a, p, na_far, nb, torch.tensor([1.0, 1.0]), margin=0.1)
    assert h2.item() == 0.0                          # positive already above the template by more than the margin


def test_loss_decreases_when_the_positive_moves_closer():
    import torch
    F = torch.nn.functional
    a = F.normalize(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), dim=-1)
    na = F.normalize(torch.tensor([[0.8, 0.6, 0.0], [0.6, 0.8, 0.0]]), dim=-1)
    nb = F.normalize(torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]), dim=-1)
    far = F.normalize(torch.tensor([[0.5, 0.0, 0.9], [0.0, 0.5, 0.9]]), dim=-1)
    near = F.normalize(torch.tensor([[1.0, 0.1, 0.0], [0.1, 1.0, 0.0]]), dim=-1)
    f = torch.tensor([1.0, 1.0])
    assert K.l2_loss(a, near, na, nb, f)[0].item() < K.l2_loss(a, far, na, nb, f)[0].item()


def test_lr_schedule_warmup_then_decay_to_zero():
    steps = 100
    lrs = [K.lr_at(s, steps, 1e-4) for s in range(steps)]
    assert lrs[0] < lrs[4] and max(lrs) == pytest.approx(1e-4, rel=0.01)
    assert lrs[-1] <= 1e-4 / 90 and all(x >= 0 for x in lrs)
    assert all(lrs[i] >= lrs[i + 1] for i in range(5, steps - 1))


def test_ndcg5():
    assert K.ndcg5([3, 2, 1, 0, 0], [3, 2, 1, 0, 0, 0]) == pytest.approx(1.0)
    assert K.ndcg5([0, 0, 0, 0, 0], [3, 0]) == 0.0
    assert K.ndcg5([0, 0], [0, 0]) == 0.0                                 # no gain in the pool: 0, not NaN
    worse = K.ndcg5([1, 3, 2, 0, 0], [3, 2, 1])
    assert 0 < worse < 1
    assert K.ndcg5([3, 0, 0, 0, 0, 9], [3, 9]) == pytest.approx(3 / (9 + 3 / math.log2(3)))   # the run has 3 in first place; the ideal puts the 9 first


def test_gain_of_zeroes_templates():
    assert T.gain_of(3, 1) == 0.0 and T.gain_of(3, 0) == 3.0
