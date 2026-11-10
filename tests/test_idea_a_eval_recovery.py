import json
import random
from types import SimpleNamespace as NS

import polars as pl
import pytest

from bank import idea_a_eval as E


@pytest.fixture(autouse=True)
def isolated_input_status(tmp_path, monkeypatch):
    path = tmp_path / "input_status.parquet"
    pl.DataFrame(schema={"id": pl.String, "text": pl.String, "status": pl.String}).write_parquet(path)
    monkeypatch.setattr(E.I, "TEXT_A", path)


def response(key, text="valid", input_tokens=100, output_tokens=10):
    msg = NS(content=[NS(text=text, type="text")], usage=NS(input_tokens=input_tokens, output_tokens=output_tokens), stop_reason="end_turn")
    return NS(custom_id=key, result=NS(type="succeeded", message=msg))


class FakeBatches:
    def __init__(self):
        self.created = []
        self.interrupt_poll = False
        self.interrupt_results = False
        self.answers = {}

    def create(self, requests):
        batch = "batch-" + str(len(self.created))
        self.created.append(requests)
        self.answers[batch] = [response(r["custom_id"]) for r in requests]
        return NS(id=batch)

    def retrieve(self, batch):
        if self.interrupt_poll:
            self.interrupt_poll = False
            raise InterruptedError("observation stopped")
        return NS(processing_status="ended")

    def results(self, batch):
        for i, r in enumerate(self.answers[batch]):
            yield r
            if i == 0 and self.interrupt_results:
                self.interrupt_results = False
                raise InterruptedError("stream stopped")


def invoke(tmp_path, batches, requests=None, binding=None, cap=1.0, attempts=3):
    requests = requests or [{"custom_id": x, "params": {"model": "fake", "max_tokens": 10, "messages": [{"role": "user", "content": x}]}} for x in ("a", "b")]
    client = NS(messages=NS(batches=batches))
    return E.run_batches(client, requests, binding or {"stage": "fake"}, tmp_path / "raw.jsonl", tmp_path / "state.json",
                         (1.0, 5.0), cap, lambda key, text: text == "valid", max_attempts=attempts)


def test_poll_interruption_recovers_original_batch(tmp_path):
    b = FakeBatches()
    b.interrupt_poll = True
    with pytest.raises(InterruptedError):
        invoke(tmp_path, b)
    assert json.loads((tmp_path / "state.json").read_text())["batches"][0]["id"] == "batch-0"
    rows = invoke(tmp_path, b)
    assert len(rows) == 2 and len(b.created) == 1


def test_partial_ingest_is_idempotent_and_cannot_rebind(tmp_path):
    b = FakeBatches()
    b.interrupt_results = True
    with pytest.raises(InterruptedError):
        invoke(tmp_path, b)
    with pytest.raises(ValueError, match="manifest"):
        invoke(tmp_path, b, binding={"stage": "changed candidate IDs"})
    invoke(tmp_path, b)
    rows = [json.loads(s) for s in (tmp_path / "raw.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    assert sum(r["usd"] for r in rows) == pytest.approx(0.0003)
    assert len(b.created) == 1


def test_request_prompt_mutation_is_refused(tmp_path):
    b = FakeBatches()
    invoke(tmp_path, b)
    changed = [{"custom_id": x, "params": {"model": "fake", "max_tokens": 10, "messages": [{"role": "user", "content": "changed"}]}} for x in ("a", "b")]
    with pytest.raises(ValueError, match="manifest"):
        invoke(tmp_path, b, requests=changed)
    assert len(b.created) == 1


def test_ambiguous_create_cannot_resubmit(tmp_path):
    b = FakeBatches()
    create = b.create
    def disconnected(requests):
        create(requests)
        raise InterruptedError("accepted remotely before ID reached client")
    b.create = disconnected
    with pytest.raises(InterruptedError):
        invoke(tmp_path, b)
    with pytest.raises(RuntimeError, match="ambiguous"):
        invoke(tmp_path, b)
    assert len(b.created) == 1


def test_incomplete_provider_stream_is_recovered_without_resubmit(tmp_path):
    b = FakeBatches()
    b.interrupt_poll = True
    with pytest.raises(InterruptedError):
        invoke(tmp_path, b)
    missing = b.answers["batch-0"].pop()
    with pytest.raises(RuntimeError, match="incomplete"):
        invoke(tmp_path, b)
    b.answers["batch-0"].append(missing)
    assert len(invoke(tmp_path, b)) == 2 and len(b.created) == 1


def test_interrupted_jsonl_tail_is_recovered_from_original_batch(tmp_path):
    b = FakeBatches()
    b.interrupt_results = True
    with pytest.raises(InterruptedError):
        invoke(tmp_path, b)
    with (tmp_path / "raw.jsonl").open("ab") as f:
        f.write(b'{"batch":"batch-0","custom_id":"b","text":"truncated')
    assert len(invoke(tmp_path, b)) == 2 and len(b.created) == 1
    assert len((tmp_path / "raw.jsonl").read_text().splitlines()) == 2


def test_completed_receipt_with_missing_result_is_rejected(tmp_path):
    b = FakeBatches()
    invoke(tmp_path, b)
    raw = tmp_path / "raw.jsonl"
    raw.write_text(raw.read_text().splitlines()[0] + "\n")
    with pytest.raises(RuntimeError, match="incomplete persisted"):
        invoke(tmp_path, b)
    assert len(b.created) == 1


def test_reservation_limits_batch_size(tmp_path):
    b = FakeBatches()
    r = {"custom_id": "a", "params": {"model": "fake", "max_tokens": 10, "messages": [{"role": "user", "content": "a"}]}}
    bound = E.request_cost_bound(r, (1.0, 5.0))
    invoke(tmp_path, b, cap=bound * 1.1)
    assert [len(requests) for requests in b.created] == [1, 1]
    receipts = json.loads((tmp_path / "state.json").read_text())["batches"]
    assert all(x["reserved_usd"] <= bound * 1.1 for x in receipts)


def test_invalid_paid_reply_is_recorded_and_budget_reserved(tmp_path):
    b = FakeBatches()
    original = b.create
    def invalid(requests):
        r = original(requests)
        b.answers[r.id] = [response(x["custom_id"], "invalid", 100, 10) for x in requests]
        return r
    b.create = invalid
    with pytest.raises(RuntimeError, match="incomplete"):
        invoke(tmp_path, b, attempts=1)
    rows = [json.loads(s) for s in (tmp_path / "raw.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and not any(r["ok"] for r in rows)
    assert sum(r["usd"] for r in rows) == pytest.approx(0.0003)
    with pytest.raises(RuntimeError, match="incomplete"):
        invoke(tmp_path, b, attempts=1)
    assert len(b.created) == 1  # retry allowance survives a process restart
    other = tmp_path / "zero"
    with pytest.raises(RuntimeError, match="budget"):
        invoke(other, FakeBatches(), cap=0.0)
    assert json.loads((other / "state.json").read_text())["batches"] == []


def score_fixture(tmp_path, monkeypatch):
    tq = ["q0", "q1"]
    ls = {q: [f"{q}c{i}" for i in range(5)] for q in tq}
    lists = {s: ls for s in ("A0", "A1", "B0", "B1")}
    (tmp_path / "lists.json").write_text(json.dumps(lists))
    rows = [{"qid": q, "cid": c, "verdict": "exact", "relation": "copy"} for q, cs in ls.items() for c in cs]
    rows[-1]["verdict"] = "review"
    rows[-1]["relation"] = "none"
    pl.DataFrame(rows).write_parquet(tmp_path / "judge.parquet")
    monkeypatch.setattr(E, "OUT", tmp_path)
    monkeypatch.setattr(E, "LISTS", tmp_path / "lists.json")
    monkeypatch.setattr(E, "RES_J", tmp_path / "judge.parquet")
    monkeypatch.setattr(E, "REPORT", tmp_path / "report.json")
    monkeypatch.setattr(E, "EXPECTED_TEST_QUERIES", 2)
    monkeypatch.setattr(E, "test_queries", lambda: tq)
    monkeypatch.setattr(E, "families", lambda: {x: x for x in tq + [r["cid"] for r in rows]})
    return lists


def test_score_is_provisional_and_does_not_claim_goal_at_ninety(tmp_path, monkeypatch):
    score_fixture(tmp_path, monkeypatch)
    E.score()
    r = json.loads(E.REPORT.read_text())
    assert r["provisional"] and r["goal_complete"] is False
    assert r["systems"]["A1"]["judge_threshold_exceeded"] is False
    assert r["systems"]["A1"]["target_90_reached"] is False
    assert r["human_check"]["complete"] is False
    assert r["systems"]["A1"]["copy_share_of_shown"] == 0.9


def test_missing_query_is_not_silently_counted_as_full_evaluation(tmp_path, monkeypatch):
    lists = score_fixture(tmp_path, monkeypatch)
    del lists["A1"]["q1"]
    E.LISTS.write_text(json.dumps(lists))
    with pytest.raises(ValueError, match="query"):
        E.score()


def test_lists_refuses_unlabelled_a0_query_but_all_no_is_valid_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "test_queries", lambda: ["q0", "q1"])
    monkeypatch.setattr(E, "families", lambda: {x: x for x in ("q0", "q1", "c0", "c1")})
    monkeypatch.setattr(E, "EXPECTED_TEST_QUERIES", 2)
    monkeypatch.setattr(E, "LISTS", tmp_path / "lists.json")
    for module, name in ((E.B, "RES"), (E.B, "POOL"), (E, "RES_L2"), (E, "POOL_L2")):
        path = tmp_path / (module.__name__.split(".")[-1] + name + ".parquet")
        monkeypatch.setattr(module, name, path)
    rows = [{"qid": f"q{i}", "cid": f"c{i}", "z_rank": 1, "verdict": "no", "relation": "none"} for i in range(2)]
    for path in (E.B.RES, E.B.POOL, E.RES_L2, E.POOL_L2):
        pl.DataFrame(rows).write_parquet(path)
    pl.DataFrame(rows[:1]).write_parquet(E.B.RES)
    with pytest.raises(ValueError, match="incomplete pool/rerank"):
        E.lists()
    assert not E.LISTS.exists()
    pl.DataFrame(rows).write_parquet(E.B.RES)
    E.lists()
    ls = json.loads(E.LISTS.read_text())
    assert ls["A0"] == {"q0": [], "q1": []} and ls["A1"] == ls["A0"]


def test_complete_raw_and_text_duplicate_families_are_combined(tmp_path, monkeypatch):
    from bank import idea_a_train as T
    monkeypatch.setattr(E, "BANK", tmp_path)
    pl.DataFrame({"id": ["q", "c1", "c2"]}).write_parquet(tmp_path / "items.parquet")
    monkeypatch.setattr(T, "families", lambda items: {"q": "q", "c1": "p1", "c2": "p2"})
    def text_closure(fam):
        assert fam == {"q": "q", "c1": "p1", "c2": "p2"}
        return {"q": "q", "c1": "same", "c2": "same"}
    monkeypatch.setattr(E.B, "text_families", text_closure)
    assert E.first_per_family(["c1", "c2"], E.families()) == ["c1"]


def test_judge_hundred_percent_still_requires_human_and_quality_gate(tmp_path, monkeypatch):
    score_fixture(tmp_path, monkeypatch)
    pl.read_parquet(E.RES_J).with_columns(pl.lit("exact").alias("verdict"), pl.lit("apply").alias("relation")).write_parquet(E.RES_J)
    E.score()
    r = json.loads(E.REPORT.read_text())
    assert r["systems"]["A1"]["judge_threshold_exceeded"] is True
    assert r["systems"]["A1"]["target_90_reached"] is False
    assert r["acceptance"]["passes_quality_gate"] is False
    assert not r["protocol_complete"] and not r["goal_complete"]


def test_yes_coverage_is_distinct_from_nonempty_coverage(tmp_path, monkeypatch):
    score_fixture(tmp_path, monkeypatch)
    rows = pl.read_parquet(E.RES_J).to_dicts()
    for row in rows:
        row.update(verdict="no" if row["qid"] == "q1" else "exact", relation="none" if row["qid"] == "q1" else "apply")
    pl.DataFrame(rows).write_parquet(E.RES_J)
    E.score()
    a1 = json.loads(E.REPORT.read_text())["systems"]["A1"]
    assert a1["coverage"] == 0.5 and a1["shown_coverage"] == 1.0


def human_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "OUT", tmp_path)
    monkeypatch.setattr(E, "LISTS", tmp_path / "lists.json")
    monkeypatch.setattr(E, "RES_J", tmp_path / "judge.parquet")
    ls = {"A1": {f"q{i}": [f"c{i}"] for i in range(41)}}
    E.LISTS.write_text(json.dumps(ls))
    rows = [{"qid": f"q{i}", "cid": f"c{i}", "verdict": "review" if i == 0 else "exact", "relation": "apply"} for i in range(41)]
    pl.DataFrame(rows).write_parquet(E.RES_J)
    status, _ = E.human_check(ls, rows)
    manifest = json.loads((tmp_path / "test_human_manifest.json").read_text())
    pairs = {tuple(p) for p in manifest["sample_pairs"] + manifest["review_pairs"]}
    answers = {"schema": "idea_a_test_human_v1", "manifest_sha256": status["manifest_sha256"], "source": "user", "reviewer": "fixture human",
               "answers": [{"qid": q, "cid": c, "verdict": "exact", "relation": "apply"} for q, c in sorted(pairs)]}
    (tmp_path / "answers").mkdir()
    return ls, rows, answers


def test_human_receipt_requires_sample_reviews_and_source_binding(tmp_path, monkeypatch):
    ls, rows, answers = human_fixture(tmp_path, monkeypatch)
    path = tmp_path / "answers" / "test_review.json"
    path.write_text(json.dumps(answers))
    status, resolved = E.human_check(ls, rows)
    assert status["complete"] and status["sample_checked"] == 40 and status["human_yes_count"] == 40
    assert status["reviews_resolved"] == 1 and resolved[("q0", "c0")]["verdict"] == "exact"
    answers["answers"].pop(0)
    path.write_text(json.dumps(answers))
    assert E.human_check(ls, rows)[0]["complete"] is False
    answers["manifest_sha256"] = "wrong"
    path.write_text(json.dumps(answers))
    with pytest.raises(ValueError, match="receipt"):
        E.human_check(ls, rows)


def test_human_receipt_cannot_invent_pair_or_follow_mutated_source(tmp_path, monkeypatch):
    ls, rows, answers = human_fixture(tmp_path, monkeypatch)
    answers["answers"].append({"qid": "unknown", "cid": "unknown", "verdict": "exact", "relation": "apply"})
    (tmp_path / "answers" / "test_review.json").write_text(json.dumps(answers))
    with pytest.raises(ValueError, match="pair"):
        E.human_check(ls, rows)
    E.LISTS.write_text("changed")
    with pytest.raises(ValueError, match="source changed"):
        E.human_check(ls, rows)


def complete_user_fixture(tmp_path, rankings, rows):
    status, _ = E.human_check(rankings, rows)
    manifest = json.loads((tmp_path / "test_human_manifest.json").read_text())
    required = {tuple(p) for p in manifest["sample_pairs"] + manifest["review_pairs"]}
    source = {(r["qid"], r["cid"]): r for r in rows}
    answers = [{**source[p], "verdict": "exact" if source[p]["verdict"] == "review" else source[p]["verdict"]} for p in sorted(required)]
    (tmp_path / "answers").mkdir(exist_ok=True)
    (tmp_path / "answers" / "test_review.json").write_text(json.dumps({
        "schema": "idea_a_test_human_v1", "source": "user", "reviewer": "SYNTHETIC FIXTURE ONLY",
        "manifest_sha256": status["manifest_sha256"], "answers": answers}))


def test_full_eighty_gate_cannot_adopt_missing_model_and_reports_human_by_system(tmp_path, monkeypatch):
    queries = [f"q{i:02d}" for i in range(80)]
    baseline = {q: [q + "-negative"] for q in queries}
    candidate = {q: [q + "-positive"] for q in queries}
    rankings = {"A0": baseline, "A1": candidate, "B0": baseline, "B1": candidate}
    rows = ([{"qid": q, "cid": q + "-negative", "verdict": "no", "relation": "none"} for q in queries] +
            [{"qid": q, "cid": q + "-positive", "verdict": "exact", "relation": "apply"} for q in queries])
    monkeypatch.setattr(E, "OUT", tmp_path)
    monkeypatch.setattr(E, "LISTS", tmp_path / "lists.json")
    monkeypatch.setattr(E, "RES_J", tmp_path / "judge.parquet")
    monkeypatch.setattr(E, "REPORT", tmp_path / "score.json")
    monkeypatch.setattr(E, "test_queries", lambda: queries)
    monkeypatch.setattr(E, "families", lambda: {i: i for i in queries + [r["cid"] for r in rows]})
    assert E.EXPECTED_TEST_QUERIES == 80
    E.LISTS.write_text(json.dumps(rankings))
    pl.DataFrame(rows).write_parquet(E.RES_J)
    complete_user_fixture(tmp_path, rankings, rows)
    E.score()
    report = json.loads(E.REPORT.read_text())
    assert report["query_count"] == 80 and report["human_check"]["complete"]
    assert report["acceptance"]["passes_quality_gate"] and report["systems"]["A1"]["judge_threshold_exceeded"]
    assert report["model"]["ready"] is False
    assert report["acceptance"]["trained_system_accepted"] is False
    assert not report["protocol_complete"] and not report["goal_complete"]
    assert report["human_check"]["human_yes_count"] == 19
    assert report["human_check"]["human_yes_share_of_sample"] == 0.475
    for system in ("A1", "B1"):
        assert report["systems"][system]["human_sample_checked"] == 19
        assert report["systems"][system]["human_sample_yes_count"] == 19
        assert report["systems"][system]["human_sample_yes_share"] == 1.0
    for system in ("A0", "B0"):
        assert report["systems"][system]["human_sample_checked"] == 21
        assert report["systems"][system]["human_sample_yes_count"] == 0
        assert report["systems"][system]["human_sample_yes_share"] == 0.0


def test_human_system_sample_counts_shared_pairs_excludes_review_only_and_has_null_when_empty(tmp_path, monkeypatch):
    pairs = [(f"q{i:02d}", f"c{i:02d}") for i in range(41)]
    sample = random.Random(0).sample(pairs, 40)
    excluded = next(iter(set(pairs) - set(sample)))
    all_pairs = {q: [c] for q, c in pairs}
    rankings = {"A0": all_pairs, "A1": {excluded[0]: [excluded[1]]},
                "B0": {q: [c] for q, c in sample[:2]}, "B1": {q: [] for q, _ in pairs}}
    rows = [{"qid": q, "cid": c, "verdict": "review" if (q, c) == excluded else "exact", "relation": "apply"} for q, c in pairs]
    monkeypatch.setattr(E, "OUT", tmp_path)
    monkeypatch.setattr(E, "LISTS", tmp_path / "lists.json")
    monkeypatch.setattr(E, "RES_J", tmp_path / "judge.parquet")
    E.LISTS.write_text(json.dumps(rankings))
    pl.DataFrame(rows).write_parquet(E.RES_J)
    complete_user_fixture(tmp_path, rankings, rows)
    human, resolved = E.human_check(rankings, rows)
    assert human["complete"] and human["sample_checked"] == 40 and len(resolved) == 41
    assert human["systems"]["A0"]["human_sample_checked"] == 40
    assert human["systems"]["B0"]["human_sample_checked"] == 2  # counted for both systems that showed them
    for system in ("A1", "B1"):
        assert human["systems"][system] == {"human_sample_checked": 0, "human_sample_yes_count": 0, "human_sample_yes_share": None}


def missing_query_fixture(tmp_path, monkeypatch):
    queries = [f"missing-fixture-q{i:02d}" for i in range(80)]
    rows = [{"qid": q, "cid": f"c{i:02d}", "z_rank": 1, "verdict": "exact", "relation": "apply"} for i, q in enumerate(queries)]
    texts = [{"id": q, "text": "Nonempty leftover OCR", "status": "missing" if i < 3 else "complete"} for i, q in enumerate(queries)]
    pl.DataFrame(texts).write_parquet(E.I.TEXT_A)
    monkeypatch.setattr(E, "OUT", tmp_path)
    monkeypatch.setattr(E, "LISTS", tmp_path / "lists.json")
    monkeypatch.setattr(E, "RES_J", tmp_path / "judge.parquet")
    monkeypatch.setattr(E, "REPORT", tmp_path / "score.json")
    monkeypatch.setattr(E, "test_queries", lambda: queries)
    monkeypatch.setattr(E, "families", lambda: {i: i for i in queries + [r["cid"] for r in rows]})
    for module, name in ((E.B, "RES"), (E.B, "POOL"), (E, "RES_L2"), (E, "POOL_L2")):
        path = tmp_path / (module.__name__.split(".")[-1] + name + ".parquet")
        monkeypatch.setattr(module, name, path)
        pl.DataFrame(rows).write_parquet(path)
    return queries, rows, texts


def test_missing_queries_stay_in_all_eighty_with_zero_score(tmp_path, monkeypatch):
    queries, rows, _ = missing_query_fixture(tmp_path, monkeypatch)
    E.lists()
    rankings = json.loads(E.LISTS.read_text())
    for system in rankings.values():
        assert set(system) == set(queries)
        assert all(system[q] == [] for q in queries[:3])
        assert all(len(system[q]) == 1 for q in queries[3:])
    pl.DataFrame(rows[3:]).write_parquet(E.RES_J)
    E.score()
    report = json.loads(E.REPORT.read_text())
    assert report["query_count"] == 80
    assert report["input_support"]["missing_query_ids"] == queries[:3]
    for name in rankings:
        assert report["systems"][name]["shown"] == 77
        assert report["systems"][name]["mean_yes_at_5"] == 77 / 80
        assert report["systems"][name]["coverage"] == 77 / 80


def test_missing_query_label_exception_does_not_hide_nonmissing_label_gap(tmp_path, monkeypatch):
    queries, rows, _ = missing_query_fixture(tmp_path, monkeypatch)
    for path in (E.B.RES, E.RES_L2):
        pl.DataFrame(rows[3:]).write_parquet(path)
    E.lists()  # exactly the explicit missing queries may lack labels
    pl.DataFrame(rows[4:]).write_parquet(E.B.RES)
    with pytest.raises(ValueError, match="incomplete pool/rerank"):
        E.lists()


@pytest.mark.parametrize("name", ["A0", "A1", "B0", "B1"])
def test_validate_rejects_nonempty_missing_query_for_every_system(tmp_path, monkeypatch, name):
    queries, rows, _ = missing_query_fixture(tmp_path, monkeypatch)
    rankings = {s: {q: [] for q in queries} for s in ("A0", "A1", "B0", "B1")}
    rankings[name][queries[0]] = [rows[0]["cid"]]
    with pytest.raises(ValueError, match="missing query"):
        E.validate_lists(rankings, queries)


@pytest.mark.parametrize("stage", ["judge", "score"])
def test_stage_read_rejects_nonempty_missing_before_context_or_results(tmp_path, monkeypatch, stage):
    queries, rows, _ = missing_query_fixture(tmp_path, monkeypatch)
    rankings = {s: {q: [] for q in queries} for s in ("A0", "A1", "B0", "B1")}
    rankings["A1"][queries[0]] = [rows[0]["cid"]]
    E.LISTS.write_text(json.dumps(rankings))
    def forbidden():
        pytest.fail("invalid missing-query ranking reached model context/client")
    monkeypatch.setattr(E.I, "load_ctx", forbidden)
    monkeypatch.setattr(E.I, "client", forbidden)
    monkeypatch.setattr(E.sys, "argv", ["idea_a_eval", stage, "--yes"])
    with pytest.raises(ValueError, match="missing query"):
        getattr(E, stage)()


def test_list_and_human_sources_refuse_text_status_change(tmp_path, monkeypatch):
    queries, rows, texts = missing_query_fixture(tmp_path, monkeypatch)
    E.lists()
    rankings = json.loads(E.LISTS.read_text())
    pl.DataFrame(rows[3:]).write_parquet(E.RES_J)
    E.human_check(rankings, rows[3:])
    texts[3]["status"] = "stem"  # still nonmissing: only provenance validation catches this drift
    pl.DataFrame(texts).write_parquet(E.I.TEXT_A)
    with pytest.raises(ValueError, match="source"):
        E.score()
    with pytest.raises(ValueError, match="source changed"):
        E.human_check(rankings, rows[3:])
