import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from test_idea_a_training import fixture_data, validation


def prepared(tmp_path):
    from bank.idea_a_training import prepare_dataset
    items, pairs = fixture_data()
    dataset = prepare_dataset(items, pairs, validation(tmp_path), set(), synthetic=True)
    rng = np.random.default_rng(5)
    vectors = {i: rng.normal(size=12).astype(float) for i in dataset["items"]}
    return dataset, vectors


def test_contrastive_projection_learns_approved_triplets_cpu(tmp_path):
    from bank.kernels.idea_a_retrieval import train_projection, triplet_loss
    dataset, vectors = prepared(tmp_path)
    model, report = train_projection(dataset, vectors, steps=80, learning_rate=0.1, dimension=8)
    assert report["final_train_loss"] < report["initial_train_loss"]
    assert triplet_loss(model, dataset, vectors, "train") == pytest.approx(report["final_train_loss"])
    assert report["negative_source"] == "explicit_approved_нет_only"
    assert model["query"].shape == (12, 8)
    assert not np.array_equal(model["query"], model["candidate"])


def test_rank_candidate_bank_handles_direction_and_exclusions(tmp_path):
    from bank.kernels.idea_a_retrieval import rank_candidates
    model = {"query": np.array([[1., 1.], [0., 1.]]), "candidate": np.eye(2)}
    vectors = {"q": np.array([1., 0.]), "positive": np.array([1., 1.]), "bad": np.array([-1., -1.]), "heldout": np.array([2., 2.])}
    result = rank_candidates(model, vectors, "q", excluded={"heldout"}, limit=5)
    assert [r["id"] for r in result] == ["positive", "bad"]


def test_real_launch_is_explicit_and_rejects_synthetic_dataset(tmp_path):
    from bank.kernels.idea_a_retrieval import run
    dataset, vectors = prepared(tmp_path)
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")
    with pytest.raises(ValueError, match="launch"):
        run(path, tmp_path / "out", launch_real=False)
    with pytest.raises(ValueError, match="synthetic"):
        run(path, tmp_path / "out", launch_real=True)


def test_standalone_synthetic_kernel_creates_receipt_without_remote_actions(tmp_path):
    from bank.idea_a_training import write_synthetic_dataset
    from bank.kernels.idea_a_retrieval import run
    path = write_synthetic_dataset(tmp_path / "staging")
    receipt = run(path, tmp_path / "out", synthetic=True, steps=10)
    assert receipt["status"] == "prepared_not_launched"
    assert receipt["real_training_launched"] is False
    assert receipt["device"] == "cpu"
    assert receipt["full_bank_ranking_count"] > 0
    assert (tmp_path / "out" / "projection.npz").exists()
    assert receipt["numeric_copy_audit"]["top5_slots"] == 5


def test_kernel_rechecks_explicit_negative_and_endpoint_split_gates(tmp_path):
    from bank.kernels.idea_a_retrieval import train_projection
    dataset, vectors = prepared(tmp_path)
    dataset["triplets"][0]["negative_id"] = dataset["triplets"][0]["positive_id"]
    with pytest.raises(ValueError, match="unlabeled/contradictory"):
        train_projection(dataset, vectors)
    dataset, vectors = prepared(tmp_path)
    train_qid = next(p["qid"] for p in dataset["pairs"] if p["split"] == "train")
    dataset["pairs"].append(dict(dataset["pairs"][0], qid=train_qid, cid="3-4", split="dev"))
    with pytest.raises(ValueError, match="leakage|duplicate"):
        train_projection(dataset, vectors)


def test_packaged_default_entrypoint_cannot_launch_training(tmp_path):
    package = Path(__file__).resolve().parents[1] / "kaggle/idea_a_retrieval_prepare"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"mode": "prepared", "launch_real_authorized": False}), encoding="utf-8")
    result = subprocess.run([sys.executable, "-X", "utf8", str(package / "kernel.py"), "--config", str(config), "--out", str(tmp_path / "out")],
                            capture_output=True, text=True, encoding="utf-8", check=False)
    assert result.returncode == 0, result.stderr
    receipt = json.loads((tmp_path / "out/receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "prepared_not_launched"
    assert receipt["real_training_launched"] is False
    assert not (tmp_path / "out/projection.npz").exists()


@pytest.mark.parametrize("config", [{"learning_rate": float("nan")}, {"learning_rate": float("inf")},
                                    {"learning_rate": -float("inf")}, {"learning_rate": True},
                                    {"temperature": float("nan")}, {"temperature": float("inf")},
                                    {"steps": True}, {"steps": 1.5}, {"dimension": True}, {"dimension": 1.5}])
def test_nonfinite_or_noninteger_training_configuration_is_rejected(tmp_path, config):
    from bank.kernels.idea_a_retrieval import train_projection
    dataset, vectors = prepared(tmp_path)
    with pytest.raises(ValueError, match="configuration"):
        train_projection(dataset, vectors, **config)


def test_overflow_cannot_emit_nonfinite_model_artifacts(tmp_path):
    from bank.idea_a_training import write_synthetic_dataset
    from bank.kernels.idea_a_retrieval import run
    path = write_synthetic_dataset(tmp_path / "staging")
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="nonfinite"):
        run(path, tmp_path / "out", synthetic=True, steps=8, learning_rate=1e308)
    assert not (tmp_path / "out/projection.npz").exists()
    assert not (tmp_path / "out/receipt.json").exists()

