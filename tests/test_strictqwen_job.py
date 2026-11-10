import copy

import pytest

from pilot.strictqwen_job import pack_problem, validate_job, parse_gpu_quota, private_metadata, terminal_status, log_gpu_usage, validate_upload_files, submission_lock


def sample_job():
    return {"model_id": "Qwen/Qwen3-Reranker-4B", "model_revision": "a" * 40,
            "pairs": [{"pair_id": "P12345678", "qid": "q", "cid": "c",
                       "query": {"statement": "query", "profile": "profile"},
                       "candidate": {"statement": "candidate", "profile": "profile"}}],
            "modes": ["statement_profile", "profile_only"], "heads": ["strict", "method", "clone"],
            "max_length": 1536, "batch_size": 2, "budget_s": 1500}


def test_problem_packing_has_no_db_answer_or_judge_labels():
    row = {"intent": "evaluate", "move": "reduce", "plan": "rearrange; substitute", "surface": "quadratic",
           "answer": "SECRET", "answer_ok": True, "grade": 3}
    assert pack_problem("statement", row) == {"statement": "statement", "profile": "Intention: evaluate\nDecisive move: reduce\nPlan: rearrange; substitute\nSurface: quadratic"}


def test_job_rejects_labels_anywhere_in_model_input():
    job = sample_job()
    assert validate_job(job) == 6
    job["pairs"][0]["candidate"]["answer"] = "leak"
    with pytest.raises(ValueError, match="fields"):
        validate_job(job)


def test_duplicate_pair_cannot_silently_duplicate_gpu_work():
    job = sample_job()
    job["pairs"].append(copy.deepcopy(job["pairs"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        validate_job(job)


def test_quota_parser_uses_gpu_row_not_tpu_or_reset_date():
    raw = "resource used remaining total refreshAt\nGPU 12.99h 17.01h 30.00h 2026-11-07\nTPU 0.00h 20.00h 20.00h 2026-11-07"
    assert parse_gpu_quota(raw) == {"used_h": 12.99, "remaining_h": 17.01, "total_h": 30.0}
    with pytest.raises(ValueError, match="GPU quota"):
        parse_gpu_quota("GPU quota unavailable")


def test_both_dataset_and_kernel_are_explicitly_private_and_use_one_input():
    dataset, kernel = private_metadata("owner", "new-job")
    assert dataset["isPrivate"] is True
    assert kernel["is_private"] is True
    assert kernel["dataset_sources"] == ["owner/new-job-in"]
    assert kernel["enable_gpu"] is True


def test_job_budget_cannot_exceed_the_server_timeout_or_change_model_silently():
    job = sample_job()
    job["budget_s"] = 7200
    with pytest.raises(ValueError, match="budget"):
        validate_job(job)
    job = sample_job()
    job["model_id"] = "different-model"
    with pytest.raises(ValueError, match="model"):
        validate_job(job)


def test_observation_timeout_or_word_incomplete_is_not_terminal():
    assert terminal_status('Kernel owner/job has status "complete"') == "complete"
    assert terminal_status('Kernel owner/job has status "error"') == "error"
    assert terminal_status('Kernel owner/job has status "running"') is None
    assert terminal_status('incomplete observation; no error returned') is None


def test_current_provider_enum_status_is_parsed_without_treating_running_as_terminal():
    assert terminal_status('owner/job has status "KernelWorkerStatus.COMPLETE"') == "complete"
    assert terminal_status('owner/job has status "KernelWorkerStatus.ERROR"') == "error"
    assert terminal_status('owner/job has status "KernelWorkerStatus.RUNNING"') is None


def test_gpu_usage_counts_both_allocated_cards_and_is_logged_once(tmp_path):
    state = {"kernel": "owner/new-job", "allocated_cards": 2, "reserved_card_hours": 1.0}
    ledger = tmp_path / "ledger.jsonl"
    assert log_gpu_usage(state, {"wall_total_s": 600}, ledger) == pytest.approx(1 / 3)
    assert log_gpu_usage(state, {"wall_total_s": 600}, ledger) == pytest.approx(1 / 3)
    assert len(ledger.read_text().splitlines()) == 1


def test_missing_runtime_manifest_is_charged_conservatively(tmp_path):
    state = {"kernel": "owner/new-job", "allocated_cards": 2, "reserved_card_hours": 1.0}
    assert log_gpu_usage(state, None, tmp_path / "ledger.jsonl") == 1.0


def test_upload_allowlist_is_rechecked_after_preparation(tmp_path):
    input_dir, kernel_dir = tmp_path / "input", tmp_path / "kernel"
    input_dir.mkdir(); kernel_dir.mkdir()
    for name in ["job.json", "strictqwen.py", "dataset-metadata.json"]:
        (input_dir / name).write_text("prepared")
    for name in ["kernel.py", "kernel-metadata.json"]:
        (kernel_dir / name).write_text("prepared")
    validate_upload_files(input_dir, kernel_dir)
    (input_dir / "private-labels.json").write_text("must not upload")
    with pytest.raises(ValueError, match="upload directory"):
        validate_upload_files(input_dir, kernel_dir)
    (input_dir / "private-labels.json").unlink()
    (kernel_dir / "nested").mkdir()
    (kernel_dir / "nested" / "secret.txt").write_text("must not upload")
    with pytest.raises(ValueError, match="upload directory"):
        validate_upload_files(input_dir, kernel_dir)


def test_only_one_launcher_can_hold_the_submission_lock(tmp_path):
    lock = tmp_path / "submit.lock"
    with submission_lock(lock):
        assert lock.is_file()
        with pytest.raises(RuntimeError, match="launcher"):
            with submission_lock(lock):
                pass
    assert not lock.exists()
