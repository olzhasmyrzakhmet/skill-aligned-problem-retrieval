import json
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from bank import idea_a_train as T


def pair(q, c, verdict, rank=1):
    return {"qid": q, "cid": c, "verdict": verdict, "relation": "apply", "failed": 5, "z_rank": rank}


def miniature(tmp_path, monkeypatch):
    from bank import idea_a_bank as B
    bank = tmp_path / "bank"
    (bank / "idea_a").mkdir(parents=True)
    raw = tmp_path / "raw"
    raw.mkdir()
    qv, qt = sorted(["q0", "q1"], key=lambda q: T.h("val", q))
    ids = [qv, qt, "vp", "vn", "tp", "tn", "held", "review", "empty", "missing"]
    pl.DataFrame({"id": ids, "dup_group": ids}).write_parquet(bank / "items.parquet")
    pl.DataFrame({"id": ids, "text": ["" if i == "empty" else f"text-{i}" for i in ids],
                  "status": ["missing" if i == "missing" else "ok" for i in ids]}).write_parquet(bank / "idea_a" / "text_a.parquet")
    duplicate_edges = bank / "idea_a" / "dup_edges.parquet"
    pl.DataFrame(schema={"a": pl.String, "b": pl.String, "j": pl.Float32}).write_parquet(duplicate_edges)
    monkeypatch.setattr(B, "DUPS", duplicate_edges)
    pl.DataFrame({"id": ids, "parentProblemId": [None] * len(ids)}, schema_overrides={"parentProblemId": pl.String}).write_parquet(raw / "part.parquet")
    (bank / "eval17_a_test").mkdir()
    (bank / "eval17_a_test" / "queries.json").write_text(json.dumps({"queries": ["held"]}))
    rows = [pair(qv, "vp", "exact"), pair(qv, "vn", "no", 2), pair(qv, "held", "exact", 3),
            pair(qv, "review", "review", 4), pair(qv, "empty", "no", 5), pair(qv, "missing", "no", 6),
            pair(qt, "vp", "exact"), pair(qt, "vn", "no", 2), pair(qt, "tp", "exact", 3), pair(qt, "tn", "no", 4)]
    labels = bank / "idea_a" / "rerank_a.parquet"
    pl.DataFrame(rows).write_parquet(labels)
    monkeypatch.setattr(T, "BANK", bank)
    original_held = T.held_ids
    monkeypatch.setattr(T, "held_ids", lambda bank_arg=None: original_held(bank_arg or bank))
    monkeypatch.setattr(T, "KDATA", tmp_path / "kaggle")
    monkeypatch.setattr(T.C, "ROOT", tmp_path)
    monkeypatch.setattr(T, "RAW_DIR", raw, raising=False)
    monkeypatch.setattr(T, "N_VAL", 1)
    monkeypatch.setattr(T, "MIN_TRAIN", 1)
    return bank, labels


def test_all_reservations_and_review_endpoints_are_discovered(tmp_path):
    ids = [f"00000000-0000-0000-0000-{i:012d}" for i in range(4)]
    for name, payload in [("eval17_a_test", [ids[0]]), ("eval_idea_a_support_dev_20261104", {"queries": [ids[1]]})]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "queries.json").write_text(json.dumps(payload))
    (tmp_path / "expert_key.json").write_text(json.dumps({"pairs": [{"qid": ids[2], "cid": ids[3]}]}))
    assert T.held_ids(tmp_path) == set(ids)


def test_external_parent_chain_connects_bank_families(tmp_path):
    items = pl.DataFrame({"id": ["a", "b", "independent"], "dup_group": ["a", "b", "independent"]})
    # The connecting edge is intentionally in an earlier file than its frontier.
    p0, p1 = tmp_path / "0.parquet", tmp_path / "1.parquet"
    pl.DataFrame({"id": ["x", "y"], "parentProblemId": ["root", "root"]}).write_parquet(p0)
    pl.DataFrame({"id": ["a", "b"], "parentProblemId": ["x", "y"]}).write_parquet(p1)
    fam = T.families(items, raw_paths=[p0, p1])
    assert fam["a"] == fam["b"]
    assert fam["a"] != fam["independent"]
    assert fam["root"] == fam["a"]


def test_build_purges_validation_candidates_and_held_from_selection(tmp_path, monkeypatch):
    _, labels = miniature(tmp_path, monkeypatch)
    T.build(labels)
    job = json.loads((T.KDATA / f"{T.JOB}_in" / "job.json").read_text(encoding="utf-8"))
    val_texts = {v["q"] for v in job["val"]} | {c["text"] for v in job["val"] for c in v["cands"]}
    train_texts = {e[k].removeprefix(T.INSTRUCTION) for e in job["train"] for k in ("anchor", "positive", "neg_a", "neg_b")}
    assert not train_texts & val_texts
    assert "text-held" not in val_texts
    assert "text-review" not in val_texts
    assert "text-missing" not in val_texts
    assert "" not in val_texts
    package = T.check_ready_package()["package_files"]
    assert "idea_a_lora.py" in package and "idea_a_model.py" in package
    assert "l2train.py" not in package


def test_failed_rebuild_preserves_previous_package_but_blocks_push(tmp_path, monkeypatch):
    _, labels = miniature(tmp_path, monkeypatch)
    T.build(labels)
    job_path = T.KDATA / f"{T.JOB}_in" / "job.json"
    before = job_path.read_bytes()
    monkeypatch.setattr(T, "MIN_TRAIN", 1000)
    with pytest.raises((SystemExit, ValueError)):
        T.build(labels)
    assert job_path.read_bytes() == before
    with pytest.raises((SystemExit, ValueError), match="build|ready|failed"):
        T.check_ready_package()


def test_package_hash_guard_detects_changed_job(tmp_path, monkeypatch):
    _, labels = miniature(tmp_path, monkeypatch)
    T.build(labels)
    T.check_ready_package()
    path = T.KDATA / f"{T.JOB}_in" / "job.json"
    path.write_text("{}")
    with pytest.raises((SystemExit, ValueError), match="hash|changed"):
        T.check_ready_package()


def test_package_rejects_inputs_changed_since_build(tmp_path, monkeypatch):
    _, labels = miniature(tmp_path, monkeypatch)
    T.build(labels)
    pl.read_parquet(labels).head(1).write_parquet(labels)
    with pytest.raises(ValueError, match="source changed"):
        T.check_ready_package()


def test_gpu_ledger_idempotent_per_run(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    run = {"wall_total_s": 3600, "n_gpu": 2, "t0": 123}
    assert T.record_gpu_run(ledger, run, "run-a") is True
    assert T.record_gpu_run(ledger, run, "run-a") is False
    assert T.record_gpu_run(ledger, run, "run-b") is True
    entries = [json.loads(s) for s in ledger.read_text().splitlines()]
    assert [r["wall_h"] for r in entries] == [2.0, 2.0]


def test_failed_pull_does_not_delete_previous_output(tmp_path, monkeypatch):
    from pilot import kjob as K
    monkeypatch.setattr(T, "KDATA", tmp_path)
    out = tmp_path / f"{T.JOB}_out"
    out.mkdir()
    artifact = out / "previous_model.pt"
    artifact.write_bytes(b"preserve")
    monkeypatch.setattr(K, "kaggle", lambda *a: SimpleNamespace(returncode=1, stdout="", stderr="test download failed"))
    with pytest.raises(SystemExit):
        T.pull()
    assert artifact.read_bytes() == b"preserve"


def test_failed_staging_keeps_the_prior_package(tmp_path, monkeypatch):
    _, labels = miniature(tmp_path, monkeypatch)
    T.build(labels)
    job = T.KDATA / f"{T.JOB}_in" / "job.json"
    previous = job.read_bytes()

    def failed_copy(*args, **kwargs):
        raise OSError("simulated interrupted package copy")

    monkeypatch.setattr(T.shutil, "copy2", failed_copy)
    with pytest.raises(OSError, match="interrupted"):
        T.build(labels)
    assert job.read_bytes() == previous
    with pytest.raises(ValueError, match="ready"):
        T.check_ready_package()


def test_validation_queries_must_have_distinct_families(tmp_path, monkeypatch):
    bank, labels = miniature(tmp_path, monkeypatch)
    items = pl.read_parquet(bank / "items.parquet").with_columns(
        pl.when(pl.col("id").is_in(["q0", "q1"])).then(pl.lit("query-family")).otherwise(pl.col("dup_group")).alias("dup_group"))
    items.write_parquet(bank / "items.parquet")
    monkeypatch.setattr(T, "N_VAL", 2)
    with pytest.raises(ValueError, match="only 1 usable validation queries"):
        T.build(labels)


def test_pull_archives_previous_model_and_is_idempotent(tmp_path, monkeypatch):
    import numpy as np
    from bank.kernels.idea_a_lora import select_variant
    from pilot import kjob as K
    monkeypatch.setattr(T, "KDATA", tmp_path)
    monkeypatch.setattr(T.C, "ROOT", tmp_path)
    monkeypatch.setattr(K, "LEDGER", tmp_path / "ledger.jsonl")
    old = tmp_path / f"{T.JOB}_out"
    old.mkdir()
    (old / "previous_model.pt").write_bytes(b"preserve")

    def download(*args):
        out = Path(args[-1]) / "out"
        folder = out / "A"
        folder.mkdir(parents=True)
        (out / "run.json").write_text(json.dumps({"wall_total_s": 3600, "n_gpu": 2, "info": {"status": "ok"}}))
        (folder / "lora_state.pt").write_bytes(b"test fixture, not a real model")
        T.write_json(folder / "artifact.json", {"schema": "idea_a_lora_artifact_v1", "base_model": "test/base",
                     "base_revision": "a" * 40, "instruction": "q: ", "max_seq_length": 512,
                     "files": {"lora_state.pt": T.sha256(folder / "lora_state.pt")}})
        T.write_json(folder / "result.json", {"status": "ok", "steps_done": 2, "nan": 0, "adapter_changed": True,
                                               "val": {"ndcg5_L2": 0.8}})
        T.write_json(folder / "reload_smoke.json", {"passed": True, "artifact_sha256": T.sha256(folder / "artifact.json")})
        (folder / "ids.txt").write_text("one\ntwo")
        (folder / "q_ids.txt").write_text("query")
        np.save(folder / "L2.npy", np.eye(2, dtype=np.float32))
        np.save(folder / "L2.q.npy", np.array([[1., 0.]], dtype=np.float32))
        T.write_json(out / "selected_model.json", select_variant(out, ["A"]))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(K, "kaggle", download)
    T.pull()
    assert json.loads((old / "pull_receipt.json").read_text())["artifact_ready"] is True
    archives = list((tmp_path / f"{T.JOB}_out_archive").glob("*/previous_model.pt"))
    assert len(archives) == 1 and archives[0].read_bytes() == b"preserve"
    first = (old / "pull_receipt.json").read_bytes()
    T.pull()
    assert (old / "pull_receipt.json").read_bytes() == first
    assert len(K.LEDGER.read_text().splitlines()) == 1


def test_pair_reservations_include_both_endpoints_without_provenance_ids(tmp_path):
    from bank.idea_a_training import discover_exclusions
    folder = tmp_path / "idea_a"
    folder.mkdir()
    provenance_id = "455fe03a-0d37-2b7e-a477-a4f63cb83d41"
    for name in ("tune", "check", "reserve"):
        (folder / f"{name}_pairs.json").write_text(json.dumps({"pairs": [{"pid": "p", "qid": name + "-q", "cid": name + "-c"}],
                                                                  "excluded_ids": [provenance_id]}))
    ids, sources = discover_exclusions(tmp_path)
    assert ids == {name + suffix for name in ("tune", "check", "reserve") for suffix in ("-q", "-c")}
    assert len(sources) == 3 and all(s["sha256"] for s in sources)


@pytest.mark.parametrize("payload", [[{"qid": "q"}], [{"qid": "q", "cid": None}], {"pairs": {"qid": "q", "cid": "c"}}])
def test_malformed_pair_reservation_fails_closed(tmp_path, payload):
    from bank.idea_a_training import discover_exclusions
    (tmp_path / "idea_a").mkdir()
    (tmp_path / "idea_a" / "reserve_pairs.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="pair"):
        discover_exclusions(tmp_path)


def test_text_copy_families_purge_held_and_validation_aliases(tmp_path, monkeypatch):
    bank, labels = miniature(tmp_path, monkeypatch)
    qv, qt = sorted(["q0", "q1"], key=lambda q: T.h("val", q))
    items_path, text_path = bank / "items.parquet", bank / "idea_a" / "text_a.parquet"
    aliases = ["held_alias", "val_alias"]
    pl.concat([pl.read_parquet(items_path), pl.DataFrame({"id": aliases, "dup_group": aliases})]).write_parquet(items_path)
    pl.concat([pl.read_parquet(text_path), pl.DataFrame({"id": aliases, "text": ["text-" + i for i in aliases], "status": ["ok", "ok"]})]).write_parquet(text_path)
    pl.concat([pl.read_parquet(labels), pl.DataFrame([pair(qv, "held_alias", "exact", 7), pair(qt, "val_alias", "exact", 8)])]).write_parquet(labels)
    dup_path = bank / "idea_a" / "dup_edges.parquet"
    pl.DataFrame({"a": ["held", "vp"], "b": aliases, "j": [1., 1.]}).write_parquet(dup_path)
    T.build(labels)
    job = json.loads((T.KDATA / f"{T.JOB}_in" / "job.json").read_text(encoding="utf-8"))
    train_texts = {e[k].removeprefix(T.INSTRUCTION) for e in job["train"] for k in ("anchor", "positive", "neg_a", "neg_b")}
    val_texts = {v["q"] for v in job["val"]} | {c["text"] for v in job["val"] for c in v["cands"]}
    assert "text-held_alias" not in train_texts | val_texts
    assert "text-val_alias" not in train_texts
    assert T.check_ready_package()["status"] == "ready"
    pl.DataFrame(schema={"a": pl.String, "b": pl.String, "j": pl.Float32}).write_parquet(dup_path)
    with pytest.raises(ValueError, match="source changed"):
        T.check_ready_package()


def test_conflict_blocks_use_both_query_and_candidate_families_and_keep_direction():
    rows = [pair("q", "p", "exact"), pair("q_alias", "p_alias", "no"),
            pair("p", "q", "no"), pair("q", "clean", "ok")]
    fam = {"q": "Q", "q_alias": "Q", "p": "P", "p_alias": "P", "clean": "C"}
    assert T.conflicting_label_blocks(rows, fam) == {("Q", "P")}


def test_examples_never_use_a_family_positive_for_any_query_alias_as_negative():
    rows = [pair("q", "p1", "exact", 10), pair("q", "p2", "ok", 9), pair("q", "p3", "ok", 8),
            pair("q", "p4", "ok", 7), pair("q", "p4_alias", "no", 1), pair("q", "clean_neg", "no", 2),
            pair("q_alias", "p2_alias", "no", 3)]
    fam = {name: name for row in rows for name in (row["qid"], row["cid"])}
    fam.update(q_alias="q", p4_alias="p4", p2_alias="p2")
    examples, counts = T.examples(rows, set(), fam, set())
    assert examples
    for example in examples:
        assert example["pos"] not in {"p2", "p4"}  # Entire ambiguous blocks are removed, including positive rows.
        assert example["neg_a"] == example["neg_b"] == "clean_neg"
    assert counts["conflict_blocks_removed"] == 2
    assert counts["conflict_rows_removed"] == 4


def test_build_excludes_conflicted_candidate_families_from_validation(tmp_path, monkeypatch):
    bank, labels = miniature(tmp_path, monkeypatch)
    qv = sorted(["q0", "q1"], key=lambda q: T.h("val", q))[0]
    extra = ["conflict_copy", "clean_val_positive"]
    ip, tp = bank / "items.parquet", bank / "idea_a" / "text_a.parquet"
    pl.concat([pl.read_parquet(ip), pl.DataFrame({"id": extra, "dup_group": extra})]).write_parquet(ip)
    pl.concat([pl.read_parquet(tp), pl.DataFrame({"id": extra, "text": ["text-" + i for i in extra], "status": ["ok", "ok"]})]).write_parquet(tp)
    pl.DataFrame({"a": ["vp"], "b": ["conflict_copy"], "j": [1.]}).write_parquet(bank / "idea_a" / "dup_edges.parquet")
    pl.concat([pl.read_parquet(labels), pl.DataFrame([pair(qv, "conflict_copy", "no", 7), pair(qv, "clean_val_positive", "exact", 8)])]).write_parquet(labels)
    T.build(labels)
    package = T.KDATA / f"{T.JOB}_in"
    job = json.loads((package / "job.json").read_text(encoding="utf-8"))
    candidate_texts = {row["text"] for query in job["val"] for row in query["cands"]}
    assert "text-vp" not in candidate_texts and "text-conflict_copy" not in candidate_texts
    assert "text-clean_val_positive" in candidate_texts
    report = json.loads((package / "build_report.json").read_text(encoding="utf-8"))
    assert report["conflict_blocks_removed"] == 1 and report["conflict_rows_removed"] == 2
