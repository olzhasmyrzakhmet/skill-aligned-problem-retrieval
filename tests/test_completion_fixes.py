import json

from bank import build_demo, dna


def test_default_demo_uses_the_current_production_list():
    a = build_demo.parse_args([])
    assert a.rerank == build_demo.BANK / "rerank_final.parquet"
    assert a.d1_only is True
    raw = build_demo.parse_args(["--rerank", "data/bank/rerank.parquet"])
    assert raw.rerank.name == "rerank.parquet" and raw.d1_only is False
    dt = build_demo.parse_args(["--dt"])
    assert dt.rerank.name == "rerank_dt.parquet" and dt.d1_only is True
    hybrid = build_demo.parse_args(["--h"])
    assert hybrid.rerank.name == "rerank_h.parquet" and hybrid.dt is True


def test_eval9_reasserts_its_budget_after_lazy_helper_import(tmp_path, monkeypatch):
    ev = dna.ev
    for name in ("EVAL", "USAGE", "CAP_USD"):
        monkeypatch.setattr(ev, name, getattr(ev, name))
    monkeypatch.setattr(dna, "EVAL9", tmp_path)
    monkeypatch.setattr(dna, "eval9_queries", lambda: ["q"])
    monkeypatch.setattr(dna, "d_threshold_lists", lambda qs: {"q": ["c"]})
    (tmp_path / "rankings.json").write_text(json.dumps({"P": {"q": []}, "DT": {"q": ["c"]}}))

    def imported_helper(*args):
        ev.EVAL = tmp_path / "unrelated_eval2"
        ev.USAGE = ev.EVAL / "usage.jsonl"
        ev.CAP_USD = 8.0
        return {}

    monkeypatch.setattr(dna, "t2_flags_from_raw", imported_helper)
    monkeypatch.setattr(ev, "load_all", lambda: {"text": {}})
    monkeypatch.setattr(ev, "spent_usd", lambda: 0.0)

    def local_client():
        assert ev.EVAL == tmp_path
        assert ev.USAGE == tmp_path / "usage.jsonl"
        assert ev.CAP_USD == dna.CAP9_USD
        return object()

    monkeypatch.setattr(ev, "client", local_client)
    seen = []
    monkeypatch.setattr(ev, "judge_pairs", lambda cl, pairs, pool, text: seen.append((ev.EVAL, len(pairs))))
    dna.stage_e9judge()
    assert seen and all(folder == tmp_path for folder, _ in seen)


def test_dtfull_refuses_existing_artifacts_before_creating_a_client(tmp_path, monkeypatch):
    import pytest
    f = tmp_path / "rerank_dt.parquet"
    f.touch()
    monkeypatch.setattr(dna, "DT_FILE", f)
    monkeypatch.setattr(dna, "client", lambda: pytest.fail("must not create a client for an existing run"))
    with pytest.raises(FileExistsError, match="Existing DT"):
        dna.stage_dtfull()


def test_dtfull_checks_the_total_budget_before_submitting_any_batch(tmp_path, monkeypatch):
    import numpy as np
    import polars as pl
    import pytest
    from types import SimpleNamespace
    ids = [f"q{i}" for i in range(201)]
    space = SimpleNamespace(ids=ids, row={q: i for i, q in enumerate(ids)},
                            E={f: np.ones((201, 1)) for f in dna.FIELDS},
                            Zq=np.ones((201, 1)), Zd=np.ones((201, 1)))
    space.features = lambda qs, cs: pl.DataFrame({f: np.zeros(len(cs)) for f in dna.FEATS})
    monkeypatch.setattr(dna, "DT_FILE", tmp_path / "not_yet_created.parquet")
    monkeypatch.setattr(dna, "DNA", tmp_path)
    monkeypatch.setattr(dna, "Space", lambda: space)
    monkeypatch.setattr(dna, "Eligibility", lambda sp: SimpleNamespace(mask=lambda k: np.ones(201, dtype=bool)))
    monkeypatch.setattr(dna, "load_models", lambda: ({}, {}))
    monkeypatch.setattr(dna, "fitted", lambda: {"thresholds": {"hide_template_above": 1, "no_analog_below": 0}})
    monkeypatch.setattr(dna, "predict", lambda model, x: np.full(len(x), .5))
    monkeypatch.setattr(dna, "eval9_queries", lambda: [ids[0]])
    monkeypatch.setattr(dna, "dt_usd", lambda: 0)
    monkeypatch.setattr(dna, "CAP9_USD", -.1)
    monkeypatch.setattr(dna.rerank, "load_inputs", lambda _: ({q: "text" for q in ids}, None))
    monkeypatch.setattr(dna.pl, "read_parquet", lambda _: pl.DataFrame({"qid": []}))

    def submit(**kwargs):
        pytest.fail("a batch was submitted before checking the total budget")

    monkeypatch.setattr(dna, "client", lambda: SimpleNamespace(messages=SimpleNamespace(batches=SimpleNamespace(create=submit))))
    with pytest.raises(SystemExit, match="projected T2 cost"):
        dna.stage_dtfull()


def test_batch_identity_is_saved_before_polling(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pytest
    ev = dna.ev
    monkeypatch.setattr(ev, "EVAL", tmp_path)
    monkeypatch.setattr(ev, "USAGE", tmp_path / "usage.jsonl")
    def interrupted(batch):
        raise RuntimeError("network lost after submission")
    batches = SimpleNamespace(create=lambda **kw: SimpleNamespace(id="batch_existing"), retrieve=interrupted)
    cl = SimpleNamespace(messages=SimpleNamespace(batches=batches))
    with pytest.raises(RuntimeError, match="network lost"):
        ev.run_batch(cl, {"A__p": ("A", {"model": "test-model"})}, "test-stage")
    records = [json.loads(line) for line in (tmp_path / "batch_requests.jsonl").read_text().splitlines()]
    assert records[0]["state"] == "intent" and records[0]["ids"] == ["A__p"]
    assert records[-1]["state"] == "submitted" and records[-1]["batch"] == "batch_existing"


def test_dtfull_refuses_a_pending_manifest_before_loading_the_bank(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setattr(dna, "DT_FILE", tmp_path / "not-yet-created.parquet")
    monkeypatch.setattr(dna, "DNA", tmp_path)
    (tmp_path / "dtfull_batches.jsonl").write_text('{"state":"intent"}\n')
    monkeypatch.setattr(dna, "Space", lambda: pytest.fail("must stop before loading/resubmitting a pending run"))
    with pytest.raises(FileExistsError, match="Existing DT"):
        dna.stage_dtfull()


def test_create_timeout_keeps_an_intent_for_provider_reconciliation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pytest
    ev = dna.ev
    monkeypatch.setattr(ev, "EVAL", tmp_path)
    def uncertain_create(**kwargs):
        raise RuntimeError("outcome unknown at create")
    cl = SimpleNamespace(messages=SimpleNamespace(batches=SimpleNamespace(create=uncertain_create)))
    with pytest.raises(RuntimeError, match="outcome unknown"):
        ev.run_batch(cl, {"A__p": ("A", {"model": "test-model"})}, "create-timeout")
    records = [json.loads(line) for line in (tmp_path / "batch_requests.jsonl").read_text().splitlines()]
    assert len(records) == 1 and records[0]["state"] == "intent"
    assert records[0]["ids"] == ["A__p"] and "batch" not in records[0]
