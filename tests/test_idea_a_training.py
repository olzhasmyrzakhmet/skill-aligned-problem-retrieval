"""Safety boundaries: removing a gate or family edge must break these tests."""
import hashlib
import json

import pytest


def fixture_data():
    items, pairs = [], []
    buckets = ["same_topic_different_central_skill", "same_surface_different_calculation", "cross_topic_shared_tool"]
    for g in range(4):
        for k in range(5):
            items.append({"id": f"{g}-{k}", "ocr_text": f"Solve {g + 2}x+{k + 3}=11", "figure_description": "triangle 3 cm",
                          "dup_group": f"d{g}-{k}", "answer": "SECRET", "solution": "SECRET_SOLUTION",
                          "school": "middle", "workbookId": f"wb-{g}-{k}", "majorUnit": "중1-1", "type": "NORMAL"})
        for k in range(1, 5):
            pairs.append({"qid": f"{g}-0", "cid": f"{g}-{k}", "verdict": "точно" if k == 1 else "нет",
                          "relation": "числовая копия", "skill": "solve equation", "difficulty": "так же", "approved": True,
                          "negative_reason_bucket": None if k == 1 else buckets[k - 2]})
    return items, pairs


def validation(tmp_path):
    report = tmp_path / "validation.json"
    report.write_text(json.dumps({"passed": True, "user_accepted": True, "labeler_id": "new-labeler",
                                  "rubric_sha256": "a" * 64, "prompt_sha256": "b" * 64}), encoding="utf-8")
    return {"labeler_id": "new-labeler", "rubric_sha256": "a" * 64, "prompt_sha256": "b" * 64,
            "report_path": str(report), "report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
            "user_acceptance_ref": "user decision fixture"}


def test_refuses_unvalidated_or_tampered_labeler(tmp_path):
    from bank.idea_a_training import validate_labeler
    with pytest.raises(ValueError, match="validation"):
        validate_labeler({})
    v = validation(tmp_path)
    assert validate_labeler(v)["labeler_id"] == "new-labeler"
    (tmp_path / "validation.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        validate_labeler(v)


def test_family_transitive_raw_parents_and_dynamic_eval_exclusion(tmp_path):
    from bank.idea_a_training import family_components, discover_exclusions, prepare_dataset
    items, pairs = fixture_data()
    items += [{"id": "alias", "dup_group": "d0-1"}, {"id": "ancestor"}]
    raw = [{"id": "alias", "parentProblemId": "bridge"}, {"id": "bridge", "parentProblemId": "ancestor"}]
    families = family_components(items, raw)
    assert families["0-1"] == families["ancestor"]
    bank = tmp_path / "bank"
    directory = bank / "eval_idea_a_support_dev_20261104"
    directory.mkdir(parents=True)
    (directory / "queries.json").write_text(json.dumps({"queries": ["ancestor"]}), encoding="utf-8")
    excluded, sources = discover_exclusions(bank)
    assert "ancestor" in excluded
    result = prepare_dataset(items, pairs, validation(tmp_path), excluded, raw_records=raw)
    assert not any(p["qid"].startswith("0-") and p["cid"] == "0-1" for p in result["pairs"])
    assert "0-1" not in result["items"]
    assert sources


def test_teacher_expert_endpoint_families_excluded(tmp_path):
    from bank.idea_a_training import discover_exclusions
    (tmp_path / "teacher_key.json").write_text(json.dumps({"queries": {"Q1": {"qid": "q", "cands": {"A": {"cid": "c"}}}}}), encoding="utf-8")
    (tmp_path / "expert_key.json").write_text(json.dumps({"pairs": [{"qid": "e", "cid": "f"}]}), encoding="utf-8")
    ids, _ = discover_exclusions(tmp_path)
    assert ids == {"q", "c", "e", "f"}


def test_no_endpoint_or_transitive_family_crosses_split(tmp_path):
    from bank.idea_a_training import prepare_dataset
    items, pairs = fixture_data()
    # The same candidate connects query groups: split whole label graph too.
    pairs.append(dict(pairs[0], qid="1-0", cid="0-1"))
    result = prepare_dataset(items, pairs, validation(tmp_path), set())
    endpoints = {split: {p[k] for p in result["pairs"] if p["split"] == split for k in ("qid", "cid")} for split in ("train", "dev")}
    assert endpoints["train"] and endpoints["dev"]
    assert not endpoints["train"] & endpoints["dev"]
    assignments = {p["qid"]: p["split"] for p in result["pairs"]}
    assert assignments["0-0"] == assignments["1-0"]


def test_only_new_approved_explicit_labels_no_inferred_negatives(tmp_path):
    from bank.idea_a_training import prepare_dataset
    items, pairs = fixture_data()
    pairs[0]["verdict"] = "допустимо"
    pairs.append(dict(pairs[0], cid="1-1", verdict="разбор"))
    result = prepare_dataset(items, pairs, validation(tmp_path), set())
    assert len(result["pairs"]) == 16
    assert result["pairs"][0]["verdict"] == "допустимо"
    assert result["pairs"][0]["relation"] == "числовая копия"
    assert len(result["triplets"]) == 12
    for broken in (dict(pairs[0], verdict="3"), dict(pairs[0], approved=False), dict(pairs[1], negative_reason_bucket=None)):
        with pytest.raises(ValueError):
            prepare_dataset(items, [broken], validation(tmp_path), set())


def test_text_whitelist_keeps_digits_and_approved_support_only(tmp_path):
    from bank.idea_a_training import prepare_dataset
    items, pairs = fixture_data()
    items[0]["support"] = {"text": "UNVERIFIED", "approved": False}
    with pytest.raises(ValueError, match="support"):
        prepare_dataset(items, pairs, validation(tmp_path), set())
    items[0]["support"] = {"text": "Shared instruction", "approved": True, "source_path": "page.webp", "source_sha256": "c" * 64,
                           "verified_by": "user"}
    result = prepare_dataset(items, pairs, validation(tmp_path), set())
    text = result["items"]["0-0"]["text"]
    assert "2x+3=11" in text and "Shared instruction" in text
    assert "SECRET" not in json.dumps(result)
    assert result["items"]["0-0"]["source_fields"] == ["ocr_text", "figure_description", "approved_support"]


def test_real_build_missing_labels_writes_blocked_report(tmp_path):
    from bank.idea_a_training import build_real
    report = build_real(tmp_path / "missing.json", tmp_path / "bank", tmp_path / "raw", tmp_path / "out")
    assert report["status"] == "blocked_missing_validated_idea_a_labels"
    assert report["real_training_launched"] is False
    assert not (tmp_path / "out" / "dataset.json").exists()


def test_negative_can_have_no_relation_or_difficulty(tmp_path):
    from bank.idea_a_training import prepare_dataset
    items, pairs = fixture_data()
    for row in pairs:
        if row["verdict"] == "нет":
            row["relation"] = row["difficulty"] = None
    result = prepare_dataset(items, pairs, validation(tmp_path), set())
    assert len(result["triplets"]) == 12


def test_real_positive_requires_complete_eligibility_metadata(tmp_path):
    from bank.idea_a_training import prepare_dataset
    for field in ("school", "workbookId", "majorUnit", "type"):
        items, pairs = fixture_data()
        items[1].pop(field)
        with pytest.raises(ValueError, match="metadata"):
            prepare_dataset(items, pairs, validation(tmp_path), set())


def test_synthetic_validation_cannot_build_real_data(tmp_path):
    from bank.idea_a_training import prepare_dataset
    items, pairs = fixture_data()
    v = validation(tmp_path)
    report = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    report["labeler_id"] = "SYNTHETIC_ONLY"
    (tmp_path / "validation.json").write_text(json.dumps(report), encoding="utf-8")
    v["labeler_id"] = "SYNTHETIC_ONLY"
    v["report_sha256"] = hashlib.sha256((tmp_path / "validation.json").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="synthetic"):
        prepare_dataset(items, pairs, v, set())


def test_missing_dev_negative_category_is_reported_not_invented(tmp_path):
    from bank.idea_a_training import prepare_dataset
    items, pairs = fixture_data()
    baseline = prepare_dataset(items, pairs, validation(tmp_path), set())
    dev_qid = next(p["qid"] for p in baseline["pairs"] if p["split"] == "dev")
    pairs = [p for p in pairs if not (p["qid"] == dev_qid and p["negative_reason_bucket"] == "cross_topic_shared_tool")]
    result = prepare_dataset(items, pairs, validation(tmp_path), set())
    assert result["report"]["missing_negative_buckets_by_split"]["dev"] == ["cross_topic_shared_tool"]
    assert len(result["triplets"]) == 11


def test_claude_token_adapter_preserves_direction_and_requires_explicit_approval():
    from bank.idea_a_training import adapt_claude_rows
    pairs = [{"pid": "p1", "qid": "q", "cid": "c"}, {"pid": "p2", "qid": "c", "cid": "q"}]
    rows = [{"pid": "p1", "verdict": "exact", "relation": "copy", "difficulty": "same", "skill": "equation", "parse_ok": True, "approved": True},
            {"pid": "p2", "verdict": "no", "relation": "none", "difficulty": "none", "skill": "equation", "parse_ok": True, "approved": False,
             "negative_reason_bucket": "same_topic_different_central_skill"}]
    adapted = adapt_claude_rows(pairs, rows)
    assert [(r["qid"], r["cid"], r["verdict"], r["relation"], r["difficulty"]) for r in adapted] == [("q", "c", "точно", "числовая копия", "так же"), ("c", "q", "нет", None, None)]
    assert adapted[1]["approved"] is False
    assert adapted[1]["negative_reason_bucket"] == "same_topic_different_central_skill"


def test_rejects_numeric_copy_family_and_product_forbidden_positive(tmp_path):
    from bank.idea_a_training import prepare_dataset
    mutations = [{"workbookId": "wb-0-0"}, {"majorUnit": "중1-2"}, {"school": "high"}, {"type": "EXCLUDED_B"}, {"dup_group": "d0-0"}]
    for mutation in mutations:
        items, pairs = fixture_data()
        items[1].update(mutation)
        with pytest.raises(ValueError):
            prepare_dataset(items, pairs, validation(tmp_path), set())


def test_blocked_rebuild_invalidates_previous_prepared_dataset(tmp_path):
    from bank.idea_a_training import build_real
    output = tmp_path / "out"
    output.mkdir()
    (output / "dataset.json").write_text('{"schema":"idea_a_retrieval_dataset_v1"}', encoding="utf-8")
    build_real(tmp_path / "missing.json", tmp_path / "bank", tmp_path / "raw", output)
    assert json.loads((output / "dataset.json").read_text(encoding="utf-8")).get("schema") != "idea_a_retrieval_dataset_v1"


@pytest.mark.parametrize("malformed", [[], None, {"schema": "idea_a_training_labels_v1", "pairs": None},
                                       {"schema": "idea_a_training_labels_v1", "pairs": {}},
                                       {"schema": "idea_a_training_labels_v1", "pairs": [1]}])
def test_malformed_labels_block_and_invalidate_previous_valid_dataset(tmp_path, malformed):
    from bank.idea_a_training import build_real, prepare_dataset, write_json
    from bank.kernels.idea_a_retrieval import check_dataset
    items, pairs = fixture_data()
    valid = prepare_dataset(items, pairs, validation(tmp_path), set())
    check_dataset(valid)
    output = tmp_path / "out"
    write_json(output / "dataset.json", valid)
    write_json(output / "build_report.json", valid["report"])
    labels_path = tmp_path / "bad.json"
    write_json(labels_path, malformed)
    report = build_real(labels_path, tmp_path / "bank", tmp_path / "raw", output)
    assert report["status"] == "blocked_invalid_training_inputs"
    assert json.loads((output / "build_report.json").read_text(encoding="utf-8"))["status"] == "blocked_invalid_training_inputs"
    tombstone = json.loads((output / "dataset.json").read_text(encoding="utf-8"))
    assert tombstone["invalidated_previous_dataset"] is True
    with pytest.raises(ValueError, match="prepared new-schema"):
        check_dataset(tombstone)

