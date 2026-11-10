"""Leakage and inference boundaries for the isolated Idea A CPU candidate."""
import json
from pathlib import Path

import numpy as np
import pytest


def test_reserved_family_is_removed_from_either_endpoint():
    from bank.idea_a_cpu import filter_families
    fam = {"q": "q", "c": "shared", "held": "shared", "x": "x", "y": "y"}
    rows = [{"qid": "q", "cid": "c"}, {"qid": "c", "cid": "q"}, {"qid": "x", "cid": "y"}]
    kept, count = filter_families(rows, fam, {"held"})
    assert kept == [{"qid": "x", "cid": "y"}]
    assert count == 2


def test_exclusions_use_actual_queries_not_audit_provenance(tmp_path):
    from bank.idea_a_cpu import protected_ids
    a = "519daa1e-0fb0-553b-4e15-512aa1dab88a"
    b = "fd64256f-27eb-592d-8aa3-311120629e77"
    for name, payload in (("eval14_a_tune", [a]), ("eval_support", {"queries": [b], "excluded_ids": [a]})):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "queries.json").write_text(json.dumps(payload), encoding="utf-8")
    ids, _ = protected_ids(tmp_path, True)
    assert ids == {b}
    ids, _ = protected_ids(tmp_path, False)
    assert ids == {a, b}


def test_every_held_pair_candidate_is_reserved_except_explicit_human_development(tmp_path):
    from bank.idea_a_cpu import protected_ids
    idea = tmp_path / "idea_a"
    idea.mkdir()
    for name in ("tune", "check", "reserve", "later"):
        (idea / f"{name}_pairs.json").write_text(json.dumps([
            {"qid": f"{name}_query", "cid": f"{name}_candidate"}
        ]), encoding="utf-8")
    human, receipts = protected_ids(tmp_path, True)
    assert human == {"reserve_query", "reserve_candidate", "later_query", "later_candidate"}
    bulk, _ = protected_ids(tmp_path, False)
    assert bulk == human | {"tune_query", "tune_candidate", "check_query", "check_candidate"}
    assert {Path(r["path"]).name for r in receipts} == {"reserve_pairs.json", "later_pairs.json"}


@pytest.mark.parametrize("human_development", [True, False])
def test_expert_and_teacher_excluded_id_keys_are_still_reserved(tmp_path, human_development):
    from bank.idea_a_cpu import protected_ids
    expert = "78d0108a-3413-306a-4a4d-18546e20f2ee"
    teacher = "d8c72f32-e379-638d-5bd1-67e21464ace1"
    for name, item in (("expert_key.json", expert), ("teacher_key.json", teacher)):
        (tmp_path / name).write_text(json.dumps({"queries": [], "excluded": {item: {"note": "reserved judgment"}}}), encoding="utf-8")
    ids, sources = protected_ids(tmp_path, human_development)
    assert ids == {expert, teacher}
    assert len(sources) == 2


def write_duplicate_edges(bank, rows=()):
    import polars as pl
    (bank / "idea_a").mkdir(exist_ok=True)
    pl.DataFrame(list(rows), schema={"a": pl.String, "b": pl.String, "j": pl.Float32}).write_parquet(bank / "idea_a" / "dup_edges.parquet")


def test_fold_split_keeps_shared_candidates_and_transitive_families_together():
    from bank.idea_a_cpu import grouped_folds
    rows = [{"qid": f"q{i}", "cid": f"c{i}", "y": i % 2} for i in range(12)]
    rows[1]["cid"] = "c0"
    fam = {v: v for r in rows for k, v in r.items() if k in ("qid", "cid")}
    fam["c2"] = fam["q3"] = "bridge"
    splits, groups = grouped_folds(rows, fam, 3, 17)
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    seen = []
    for train, test in splits:
        train_fam = {fam[rows[i][k]] for i in train for k in ("qid", "cid")}
        test_fam = {fam[rows[i][k]] for i in test for k in ("qid", "cid")}
        assert not train_fam & test_fam
        seen.extend(test)
    assert sorted(seen) == list(range(12))


def test_raw_parent_closure_keeps_bridges_outside_the_bank(tmp_path):
    import polars as pl
    from bank.idea_a_cpu import family_metadata
    bank, raw = tmp_path / "bank", tmp_path / "raw"
    bank.mkdir()
    raw.mkdir()
    write_duplicate_edges(bank)
    pl.DataFrame({"id": ["q", "c", "other"], "dup_group": ["dq", "dc", "do"]}).write_parquet(bank / "items.parquet")
    pl.DataFrame({"id": ["q", "outside1", "c", "unrelated"],
                  "parentProblemId": ["outside1", "outside2", "outside2", "far"]}).write_parquet(raw / "part.parquet")
    families, _, receipt = family_metadata(bank, raw)
    assert families["q"] == families["c"]
    assert families["other"] != families["q"]
    assert receipt["connected_parent_edges"] == 3


def test_text_duplicates_close_transitively_over_parent_families_and_are_hashed(tmp_path):
    import polars as pl
    from bank.idea_a_cpu import digest, family_metadata, filter_families
    bank, raw = tmp_path / "bank", tmp_path / "raw"
    bank.mkdir()
    raw.mkdir()
    ids = ["held", "bridge", "linked", "candidate", "different_numbers", "query"]
    pl.DataFrame({"id": ids, "dup_group": ids}).write_parquet(bank / "items.parquet")
    pl.DataFrame({"id": ["linked", "candidate"], "parentProblemId": ["outside", "outside"]}).write_parquet(raw / "part.parquet")
    write_duplicate_edges(bank, [{"a": "held", "b": "bridge", "j": .9}, {"a": "bridge", "b": "linked", "j": .6}])
    families, _, receipt = family_metadata(bank, raw)
    assert len({families[k] for k in ("held", "bridge", "linked", "candidate")}) == 1
    assert families["different_numbers"] != families["held"]
    rows = [{"qid": "query", "cid": "candidate"}, {"qid": "query", "cid": "different_numbers"}]
    assert filter_families(rows, families, {"held"}) == ([rows[1]], 1)
    assert receipt["text_duplicates"]["edge_source"]["sha256"] == digest(bank / "idea_a" / "dup_edges.parquet")
    assert receipt["text_duplicates"]["edges"] == 2
    (bank / "idea_a" / "dup_edges.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        family_metadata(bank, raw)


def test_historical_audit_finds_new_leakage_and_preserves_original_files(tmp_path):
    import polars as pl
    from bank.idea_a_cpu import audit_historical_human, digest
    bank, raw, old = tmp_path / "bank", tmp_path / "raw", tmp_path / "old"
    for directory in (bank, raw, old):
        directory.mkdir()
    ids = ["q1", "c1", "q2", "c2", "heldquery"]
    pl.DataFrame({"id": ids, "dup_group": ids}).write_parquet(bank / "items.parquet")
    pl.DataFrame({"id": ids, "parentProblemId": [None] * len(ids)}, schema_overrides={"parentProblemId": pl.String}).write_parquet(raw / "part.parquet")
    write_duplicate_edges(bank, [{"a": "c1", "b": "q2", "j": .9}])
    (bank / "idea_a" / "reserve_pairs.json").write_text(json.dumps([{"qid": "heldquery", "cid": "c1"}]), encoding="utf-8")
    (old / "human_report.json").write_text(json.dumps({"status": "historical"}), encoding="utf-8")
    (old / "human_oof_predictions.json").write_text(json.dumps([
        {"pid": "one", "qid": "q1", "cid": "c1", "fold": 0},
        {"pid": "two", "qid": "q2", "cid": "c2", "fold": 1},
    ]), encoding="utf-8")
    (old / "human_model.joblib").write_bytes(b"historical artifact must not be rewritten or loaded")
    before = {p.name: digest(p) for p in old.iterdir()}
    audit = audit_historical_human(bank, old, old / "additive_audit.json", raw)
    assert audit["status"] == "HISTORICAL_DEVELOPMENT_INVALID_UNDER_CURRENT_GUARDS"
    assert audit["reserved_family_pair_collision_count"] == 2
    assert audit["cross_fold_family_collision_count"] == 1
    assert audit["original_artifacts_unchanged"]
    assert before == {name: digest(old / name) for name in before}
    with pytest.raises(ValueError, match="separate"):
        audit_historical_human(bank, old, old / "human_report.json", raw)


def test_bulk_unvalidated_labels_require_an_explicit_experiment_flag(tmp_path):
    from bank.idea_a_cpu import train_bulk
    with pytest.raises(ValueError, match="unvalidated"):
        train_bulk(tmp_path, tmp_path / "absent.parquet", tmp_path, "logistic_scalar", 1000, False)


def test_bulk_fit_is_explicitly_provisional_and_family_disjoint(tmp_path):
    import polars as pl
    from bank.idea_a_cpu import train_bulk
    bank, raw, out = tmp_path / "bank", tmp_path / "raw", tmp_path / "out"
    (bank / "emb").mkdir(parents=True)
    raw.mkdir()
    write_duplicate_edges(bank)
    ids = [f"q{i}" for i in range(1000)] + [f"c{i}" for i in range(1000)]
    pl.DataFrame({"id": ids, "dup_group": ids}).write_parquet(bank / "items.parquet")
    pl.DataFrame({"id": ids, "text": ["x+1=2"] * len(ids)}).write_parquet(bank / "ocr_prob.parquet")
    pl.DataFrame({"id": ids, "parentProblemId": [None] * len(ids)}, schema_overrides={"parentProblemId": pl.String}).write_parquet(raw / "part.parquet")
    (bank / "emb" / "ids.txt").write_text("\n".join(ids), encoding="utf-8")
    emb = np.random.default_rng(17).normal(size=(len(ids), 8)).astype(np.float32)
    np.save(bank / "emb" / "Z_txt.npy", emb)
    np.save(bank / "emb" / "Z_txt.q.npy", emb)
    labels = bank / "labels.parquet"
    pl.DataFrame({"qid": ids[:1000], "cid": ids[1000:], "verdict": ["exact" if i % 2 else "no" for i in range(1000)]}).write_parquet(labels)
    report = train_bulk(bank, labels, out, "auto", 1000, True, raw)
    assert report["status"] == "EXPERIMENTAL_UNVALIDATED_AUTOMATIC_LABELS_NOT_HUMAN_ACCURACY"
    assert report["reload_exact"]
    assert report["train_pairs"] + report["dev_pairs"] + report["cross_split_pairs_removed"] == 1000
    assert not set(report["manifest"]["training_families"]) & set(report["manifest"]["dev_families"])
    assert len(report["dev_model_comparison"]) == 3


def test_human_source_allows_only_explicit_tune_check_and_rejects_unknown_labels(tmp_path):
    from bank.idea_a_cpu import load_human
    out = tmp_path / "idea_a"
    (out / "answers").mkdir(parents=True)
    for name, verdict in (("tune", "exact"), ("check", "review")):
        (out / f"{name}_pairs.json").write_text(json.dumps([{"pid": name, "qid": "q", "cid": name}]), encoding="utf-8")
        (out / "answers" / f"{name}.json").write_text(json.dumps({"answers": [{"pid": name, "verdict": verdict}]}), encoding="utf-8")
    rows, receipt = load_human(tmp_path)
    assert len(rows) == 1 and rows[0]["y"] == 1
    assert receipt["review_count"] == 1
    assert receipt["total_answers"] == 2
    (out / "answers" / "check.json").write_text(json.dumps({"answers": [{"pid": "check", "verdict": "unknown"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="verdict"):
        load_human(tmp_path)


def test_features_ignore_labeler_outputs_and_keep_direction():
    from bank.idea_a_cpu import FeatureStore
    doc = np.array([[1., 0., 0.], [0., 1., 0.]])
    query = np.array([[0., 1., 0.], [0., 0., 1.]])
    store = FeatureStore(["q", "c"], doc, query, {}, {}, seed=17)
    base = {"qid": "q", "cid": "c"}
    x = store.transform([base])
    poisoned = dict(base, y=0, verdict="no", skill="secret", reason="answer", z_rank=1)
    assert np.array_equal(x, store.transform([poisoned]))
    assert x[0, 0] == pytest.approx(1.)
    assert store.transform([{"qid": "c", "cid": "q"}])[0, 0] == pytest.approx(0.)
    with pytest.raises(ValueError, match="finite"):
        FeatureStore(["q", "c"], np.array([[np.nan, 0., 0.], [0., 1., 0.]]), query, {}, {})


def test_metrics_count_false_positives_and_empty_acceptance():
    from bank.idea_a_cpu import metrics
    m = metrics(np.array([1, 1, 0, 0]), np.array([.9, .1, .8, .2]))
    assert m["accuracy"] == .5
    assert m["precision"] == .5
    assert m["recall"] == .5
    assert m["selected_pairs"] == 2
    empty = metrics(np.array([1, 0]), np.array([.1, .2]))
    assert empty["precision"] is None
    assert empty["selected_pairs"] == 0


def test_fitted_artifact_reloads_and_cannot_invent_inference_inputs(tmp_path):
    from bank.idea_a_cpu import fit_model, save_model, load_model, predict_matrix
    rng = np.random.default_rng(17)
    x = rng.normal(size=(50, 12)).astype(np.float32)
    y = (x[:, 0] > 0).astype(int)
    fitted = fit_model("logistic_scalar", x, y)
    before = predict_matrix(fitted, x)
    path = tmp_path / "model.joblib"
    save_model(path, fitted, {"test": True}, "logistic_scalar")
    loaded = load_model(path)
    assert np.allclose(before, predict_matrix(loaded["model"], x))
    assert ((before >= .5) == y).mean() >= .9
    with pytest.raises(ValueError, match="finite"):
        predict_matrix(loaded["model"], np.full_like(x, np.nan))


def repaired_fixture(tmp_path):
    import polars as pl
    bank = tmp_path / "bank"
    repair = bank / "emb" / "repair"
    repair.mkdir(parents=True)
    (bank / "idea_a").mkdir()
    ids = ["a", "b", "c"]
    docs = np.eye(3, dtype=np.float32)
    (bank / "emb" / "ids.txt").write_text("\n".join(ids), encoding="utf-8")
    for name in ("Z_txt.npy", "Z_txt.q.npy"):
        np.save(bank / "emb" / name, docs)
        np.save(repair / name, np.array([[1., 0., 0.]], dtype=np.float32))
    (repair / "ids.txt").write_text("b", encoding="utf-8")
    pl.DataFrame({"id": ids, "dup_group": ids}).write_parquet(bank / "items.parquet")
    pl.DataFrame({"id": ids, "text": ["original-a", "original-b", "original-c"]}).write_parquet(bank / "ocr_prob.parquet")
    pl.DataFrame({"id": ids, "text": ["original-a", "repaired-b", "original-c"], "changed": [False, True, False]}).write_parquet(bank / "idea_a" / "text_a.parquet")
    for directory, job_ids, texts in (("bankemb_in", ids, ["original-a", "original-b", "original-c"]),
                                     ("ideaembed_in", ["b"], ["repaired-b"])):
        p = tmp_path / "kaggle" / directory
        p.mkdir(parents=True)
        (p / "job.json").write_text(json.dumps({"ids": job_ids, "texts": texts, "systems": ["Z_txt"], "instruction": "same instruction"}), encoding="utf-8")
    out = tmp_path / "kaggle" / "ideaembed_out" / "out"
    out.mkdir(parents=True)
    (out / "run.json").write_text(json.dumps({"info": {"Z_txt": {"model": "Qwen/Qwen3-Embedding-4B", "dim": 3, "n": 1, "nan": 0}}}), encoding="utf-8")
    return bank


def test_repaired_profile_aligns_overlay_by_id_and_pins_text_and_vectors(tmp_path):
    from bank.idea_a_cpu import load_features
    bank = repaired_fixture(tmp_path)
    original, old_sources = load_features(bank, {})
    repaired, new_sources = load_features(bank, {}, profile="repaired")
    pair = [{"qid": "a", "cid": "b"}]
    assert original.transform(pair)[0, 0] == 0.
    assert repaired.transform(pair)[0, 0] == 1.
    assert len(new_sources) > len(old_sources)
    paths = {Path(row["path"]).name for row in new_sources}
    assert {"job.json", "text_a.parquet", "run.json"} <= paths
    assert repaired.profile_details["repaired_items"] == 1


def test_repaired_profile_refuses_missing_or_misaligned_overlay(tmp_path):
    from bank.idea_a_cpu import load_features
    bank = repaired_fixture(tmp_path)
    (bank / "emb" / "repair" / "ids.txt").write_text("c", encoding="utf-8")
    with pytest.raises(ValueError, match="align"):
        load_features(bank, {}, profile="repaired")
    (bank / "emb" / "repair" / "ids.txt").unlink()
    with pytest.raises(FileNotFoundError):
        load_features(bank, {}, profile="repaired")


def test_repaired_profile_refuses_text_changed_after_embedding(tmp_path):
    import polars as pl
    from bank.idea_a_cpu import load_features
    bank = repaired_fixture(tmp_path)
    pl.DataFrame({"id": ["a", "b", "c"], "text": ["original-a", "newer-b", "original-c"]}).write_parquet(bank / "idea_a" / "text_a.parquet")
    with pytest.raises(ValueError, match="stale.*b"):
        load_features(bank, {}, profile="repaired")


def test_pending_manual_repair_cannot_reuse_an_old_vector(tmp_path):
    from bank.idea_a_cpu import load_features
    bank = repaired_fixture(tmp_path)
    (bank / "idea_a" / "repair_manual.json").write_text(json.dumps({"schema": "idea_a_manual_repair_v1", "records": [
        {"id": "c", "stem": "new statement", "body": "target c", "replace_body": True}
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="stale.*c"):
        load_features(bank, {}, profile="repaired")


def test_prediction_pins_the_artifact_profile_and_refuses_source_drift(tmp_path):
    from bank.idea_a_cpu import load_features, fit_model, save_model, predict_file
    bank = repaired_fixture(tmp_path)
    store, sources = load_features(bank, {}, profile="repaired")
    pairs = [{"qid": "a", "cid": "b"}, {"qid": "a", "cid": "c"}]
    model = fit_model("logistic_scalar", store.transform(pairs), np.array([1, 0]))
    artifact = tmp_path / "model.joblib"
    save_model(artifact, model, {"feature_sources": sources, "feature_profile": "repaired", "status": "test"}, "logistic_scalar")
    pp, op = tmp_path / "pairs.json", tmp_path / "scores.json"
    pp.write_text(json.dumps(pairs), encoding="utf-8")
    predict_file(bank, artifact, pp, op)
    assert len(json.loads(op.read_text(encoding="utf-8"))["scores"]) == 2
    with pytest.raises(ValueError, match="profile"):
        predict_file(bank, artifact, pp, op, requested_profile="original")
    # Preserve ids/dimensions: a changed vector must still be rejected by SHA.
    np.save(bank / "emb" / "repair" / "Z_txt.npy", np.array([[0., 1., 0.]], dtype=np.float32))
    with pytest.raises(ValueError, match="source changed"):
        predict_file(bank, artifact, pp, op)
