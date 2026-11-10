import importlib
import importlib.util
import hashlib
import json
import math

import pytest


def module():
    assert importlib.util.find_spec("pilot.strictqwen_report") is not None, "evaluator implementation absent"
    return importlib.import_module("pilot.strictqwen_report")


def job_fixture():
    return {"model_id": "Qwen/Qwen3-Reranker-4B", "model_revision": "22e683669bc0f0bd69640a1354a6d0aebcfeede5",
            "modes": ["statement_profile", "profile_only"], "heads": ["strict", "method", "clone"],
            "max_length": 1536, "batch_size": 2, "budget_s": 1500,
            "pairs": [{"pair_id": p, "qid": "q", "cid": c,
                       "query": {"statement": "query", "profile": "intent"},
                       "candidate": {"statement": "candidate", "profile": "move"}}
                      for p, c in [("p1", "a"), ("p2", "b")]]}


def probe_fixture(m):
    job = job_fixture()
    rows = [{"pair_id": p["pair_id"], "qid": p["qid"], "cid": p["cid"], "mode": mode, "head": head,
             "score": 1. if p["pair_id"] == "p1" else -1., "score_type": "yes_minus_no_logit_uncalibrated"}
            for p in job["pairs"] for mode in ["statement_profile", "profile_only"] for head in ["strict", "method", "clone"]]
    manifest = {"model_id": job["model_id"], "model_revision": job["model_revision"],
                "resolved_model_revision": job["model_revision"], "job_sha256": m.canonical_hash(job),
                "instruction_sha256": "e0aaa4840b2bbceced419189882af53fe414a7a20fbc0a7f3670603989f18031",
                "modes": job["modes"], "heads": job["heads"], "score_type": "yes_minus_no_logit_uncalibrated",
                "n_expected": 12, "n_scored": 12, "complete": True, "status": "complete"}
    return job, manifest, rows


def test_ap_auc_credit_entire_tie_groups_and_ignore_input_order():
    m = module()
    assert m.discrimination([True, False, True, False], [.9, .8, .8, .1]) == pytest.approx({"ap": 5 / 6, "auc": .875})
    assert m.discrimination([True, False, True, False], [1., 1., 1., 1.]) == {"ap": .5, "auc": .5}
    assert m.discrimination([False, True, False, True], [.1, .8, .8, .9]) == pytest.approx({"ap": 5 / 6, "auc": .875})


def test_undefined_class_metrics_remain_unknown():
    assert module().discrimination([False, False], [2., 1.]) == {"ap": None, "auc": None}


def test_sigmoid_and_log_factor_preserve_extreme_rank_without_overflow():
    m = module()
    assert m.sigmoid(1000) == 1.
    assert m.sigmoid(-1000) == 0.
    assert m.factor_logscore(-1000., 1000.) == pytest.approx(-2000.)
    assert m.factor_logscore(1000., -1000.) > m.factor_logscore(50., -50.)
    assert math.isfinite(m.factor_logscore(-1000., 1000.))


@pytest.mark.parametrize("mutation", ["duplicate", "unknown_pair", "wrong_endpoint", "unknown_arm", "nan", "score_bool", "wrong_logits"])
def test_loader_rejects_corrupted_score_identity_or_value(mutation):
    m = module(); job, run, rows = probe_fixture(m)
    if mutation == "duplicate":
        rows.append(dict(rows[0])); run["n_scored"] += 1
    elif mutation == "unknown_pair":
        rows[0]["pair_id"] = "outside"
    elif mutation == "wrong_endpoint":
        rows[0]["cid"] = "wrong"
    elif mutation == "unknown_arm":
        rows[0]["head"] = "unexpected"
    elif mutation == "nan":
        rows[0]["score"] = float("nan")
    elif mutation == "score_bool":
        rows[0]["score"] = True
    elif mutation == "wrong_logits":
        rows[0].update(yes_logit=5., no_logit=1.)
    with pytest.raises(ValueError):
        m.validate_probe(job, run, rows)


@pytest.mark.parametrize("field,value", [("job_sha256", "bad"), ("model_revision", "0" * 40),
                                           ("resolved_model_revision", "0" * 40), ("instruction_sha256", "bad")])
def test_loader_rejects_wrong_provenance(field, value):
    m = module(); job, run, rows = probe_fixture(m); run[field] = value
    with pytest.raises(ValueError):
        m.validate_probe(job, run, rows)


def test_job_hash_is_canonical_and_input_rejects_label_fields():
    m = module(); job = job_fixture()
    assert m.canonical_hash(job) == m.canonical_hash(dict(reversed(list(job.items()))))
    job["pairs"][0]["strict_label"] = True
    with pytest.raises(ValueError, match="pair"):
        m.validate_job(job)


def test_partial_secondary_does_not_erase_complete_primary_or_zero_fill():
    m = module(); job, run, rows = probe_fixture(m)
    rows = [r for r in rows if not (r["pair_id"] == "p2" and r["mode"] == "profile_only" and r["head"] == "clone")]
    run.update(n_scored=11, complete=False, status="budget_exhausted")
    probe = m.validate_probe(job, run, rows)
    labels = {"p1": {"strict": True, "broad": True}, "p2": {"strict": False, "broad": True}}
    variants = m.evaluate_variants(job, probe, labels, {"q": ["a", "b"]})
    assert probe["whole_job_complete"] is False
    assert probe["coverage"]["profile_only/clone"]["n_scored"] == 1
    assert variants["statement_profile/strict"]["metrics"]["strict_discrimination"]["ap"] == 1.
    assert variants["profile_only/factor"]["metrics"] is None
    assert variants["profile_only/factor"]["n_scored"] == 1


def test_partial_primary_arm_has_no_metrics():
    m = module(); job, run, rows = probe_fixture(m)
    rows = [r for r in rows if not (r["pair_id"] == "p2" and r["mode"] == "statement_profile" and r["head"] == "strict")]
    run.update(n_scored=11, complete=False)
    probe = m.validate_probe(job, run, rows)
    labels = {"p1": {"strict": True, "broad": True}, "p2": {"strict": False, "broad": True}}
    variants = m.evaluate_variants(job, probe, labels, {"q": ["a", "b"]})
    assert variants["statement_profile/strict"]["metrics"] is None


def test_equal_query_caps_and_candidate_id_ties_use_no_labels():
    m = module()
    pairs = [{"pair_id": p, "qid": q, "cid": c} for p, q, c in [("p1", "q", "b"), ("p2", "q", "a"), ("p3", "r", "c")]]
    lists = m.rank_pairs(pairs, {"p1": 1., "p2": 1., "p3": 2.}, {"q": 1, "r": 1, "empty": 0})
    assert lists == {"q": ["a"], "r": ["c"], "empty": []}
    with pytest.raises(ValueError, match="missing"):
        m.rank_pairs(pairs, {"p1": 1., "p3": 2.}, {"q": 1, "r": 1})


def test_strict_grade_and_or_template_target_stays_separate_from_broad():
    m = module()
    assert m.frozen_label(3, 3, None, False)["strict"] is True
    assert m.frozen_label(2, 3, None, False) == {"final": 2.5, "template": False, "strict": False, "broad": True}
    assert m.frozen_label(3, 3, None, True)["strict"] is False
    with pytest.raises(ValueError, match="third"):
        m.frozen_label(3, 0, None, False)


def test_json_duplicate_keys_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        module().parse_json('{"score": 1, "score": 2}')


@pytest.mark.parametrize("corrupt", [None, "job.json", "strictqwen.py", "kernel.py"])
def test_submitted_snapshot_bytes_must_match_manifest(tmp_path, corrupt):
    m = module()
    paths = ["data/kaggle/strictqwen_probe_20261104_in/job.json",
             "data/kaggle/strictqwen_probe_20261104_in/strictqwen.py",
             "data/kaggle/strictqwen_probe_20261104_in/dataset-metadata.json",
             "kaggle/strictqwen_probe_20261104/kernel.py",
             "kaggle/strictqwen_probe_20261104/kernel-metadata.json"]
    hashes = {}
    for name in paths:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"submitted bytes")
        hashes[name] = hashlib.sha256(b"submitted bytes").hexdigest()
    manifest = tmp_path / "submission.json"
    manifest.write_text(json.dumps({"input_hashes": hashes, "state": "pulled"}), encoding="utf-8")
    if corrupt:
        target = next(tmp_path / name for name in paths if name.endswith("/" + corrupt))
        target.write_bytes(b"changed after submission")
        with pytest.raises(ValueError, match="submitted"):
            m.verify_submission(tmp_path, manifest)
    else:
        verified = m.verify_submission(tmp_path, manifest)
        assert verified["verified_file_count"] == 5
        assert verified["submitted_file_sha256"] == hashes
